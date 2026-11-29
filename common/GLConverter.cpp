// SPDX-License-Identifier: BSD-3-Clause

//#define LOG_NDEBUG 0
#define ATRACE_TAG ATRACE_TAG_VIDEO
#define LOG_TAG "GLConverter"

#include <v4l2_codec2/common/GLConverter.h>

#include <string.h>
#include <sys/stat.h>

#include <C2AllocatorGralloc.h>
#include <GLES2/gl2ext.h>
#include <ui/GraphicBuffer.h>
#include <utils/Log.h>
#include <utils/Trace.h>

namespace android {

namespace {

constexpr uint32_t fourcc(char a, char b, char c, char d) {
    return static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 8) |
           (static_cast<uint32_t>(c) << 16) | (static_cast<uint32_t>(d) << 24);
}
constexpr uint32_t kDrmFormatGR88 = fourcc('G', 'R', '8', '8');

// Source images not used for this many frames are released, so buffers of a reallocated input
// surface are not kept alive.
constexpr uint64_t kSourceIdleFrames = 30;
constexpr size_t kMaxSources = 8;

// One triangle covering the viewport.
const char kVertexShader[] = R"(#version 300 es
void main() {
    vec2 p = vec2(float((gl_VertexID & 1) << 2) - 1.0, float((gl_VertexID & 2) << 1) - 1.0);
    gl_Position = vec4(p, 0.0, 1.0);
}
)";

// One pass over the source: each fragment reads a 2x2 block of source pixels once and writes its
// four luma samples and their chroma. The luma plane is rendered as two GR88 images over its even
// and odd lines (twice the pitch, the odd one a line further), the chroma plane as one GR88 image,
// all at chroma resolution, so the three render targets match in size. BT.601 limited range with
// the coefficients of libyuv's ABGRToNV12(), including its chroma from the averaged block, so the
// GPU path produces the same output as the CPU path. Fragment row 0 is memory row 0 of the
// destination and texel row 0 is memory row 0 of the source, so no flip is needed.
const char kFragmentShader[] = R"(#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform samplerExternalOES uSrc;
uniform ivec2 uMax;
layout(location = 0) out vec4 oLumaEven;
layout(location = 1) out vec4 oLumaOdd;
layout(location = 2) out vec4 oChroma;
const vec3 kY = vec3(0.2578125, 0.50390625, 0.09765625);
void main() {
    ivec2 p0 = ivec2(gl_FragCoord.xy) * 2;
    ivec2 p1 = min(p0 + 1, uMax);
    vec3 a = texelFetch(uSrc, p0, 0).rgb;
    vec3 b = texelFetch(uSrc, ivec2(p1.x, p0.y), 0).rgb;
    vec3 c = texelFetch(uSrc, ivec2(p0.x, p1.y), 0).rgb;
    vec3 d = texelFetch(uSrc, p1, 0).rgb;
    const float o = 16.0 / 255.0;
    oLumaEven = vec4(dot(a, kY) + o, dot(b, kY) + o, 0.0, 1.0);
    oLumaOdd = vec4(dot(c, kY) + o, dot(d, kY) + o, 0.0, 1.0);
    vec3 m = (a + b + c + d) * 0.25;
    oChroma = vec4(dot(m, vec3(-0.1484375, -0.2890625, 0.4375)) + 128.0 / 255.0,
                   dot(m, vec3(0.4375, -0.3671875, -0.0703125)) + 128.0 / 255.0, 0.0, 1.0);
}
)";

bool hasExtension(const char* list, const char* name) {
    if (!list) return false;
    const size_t len = strlen(name);
    for (const char* p = list; (p = strstr(p, name)) != nullptr; p += len) {
        if ((p == list || p[-1] == ' ') && (p[len] == ' ' || p[len] == '\0')) return true;
    }
    return false;
}

GLuint compileShader(GLenum type, const char* source) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512] = {};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        ALOGE("Shader compilation failed: %s", log);
        glDeleteShader(shader);
        return 0;
    }
    return shader;
}

GLuint linkProgram(const char* fragmentSource) {
    GLuint vs = compileShader(GL_VERTEX_SHADER, kVertexShader);
    GLuint fs = compileShader(GL_FRAGMENT_SHADER, fragmentSource);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512] = {};
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        ALOGE("Program link failed: %s", log);
        glDeleteProgram(program);
        return 0;
    }
    return program;
}

}  // namespace

// static
std::unique_ptr<GLConverter> GLConverter::create() {
    std::unique_ptr<GLConverter> converter(new GLConverter);
    if (!converter->initialize()) return nullptr;
    return converter;
}

bool GLConverter::initialize() {
    mDisplay = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (mDisplay == EGL_NO_DISPLAY || !eglInitialize(mDisplay, nullptr, nullptr)) {
        ALOGW("No EGL display");
        mDisplay = EGL_NO_DISPLAY;
        return false;
    }
    const char* extensions = eglQueryString(mDisplay, EGL_EXTENSIONS);
    // EGL_EXT_image_dma_buf_import is not checked: the Android EGL loader leaves it out of the
    // extension string even though it passes EGL_LINUX_DMA_BUF_EXT images through to the driver.
    // A driver without it fails the first destination import, which disables this converter.
    for (const char* ext : {"EGL_KHR_surfaceless_context", "EGL_ANDROID_image_native_buffer",
                            "EGL_KHR_image_base"}) {
        if (!hasExtension(extensions, ext)) {
            ALOGW("Missing %s", ext);
            return false;
        }
    }
    mCreateImage = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(eglGetProcAddress("eglCreateImageKHR"));
    mDestroyImage =
            reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(eglGetProcAddress("eglDestroyImageKHR"));
    mImageTargetTexture = reinterpret_cast<void (*)(GLenum, void*)>(
            eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    if (!mCreateImage || !mDestroyImage || !mImageTargetTexture) {
        ALOGW("Missing EGLImage entry points");
        return false;
    }

    const EGLint configAttribs[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT_KHR, EGL_NONE};
    EGLConfig config;
    EGLint numConfigs = 0;
    if (!eglChooseConfig(mDisplay, configAttribs, &config, 1, &numConfigs) || numConfigs < 1) {
        ALOGW("No GLES 3 EGL config");
        return false;
    }
    if (!eglBindAPI(EGL_OPENGL_ES_API)) return false;
    const EGLint contextAttribs[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    mContext = eglCreateContext(mDisplay, config, EGL_NO_CONTEXT, contextAttribs);
    if (mContext == EGL_NO_CONTEXT) {
        ALOGW("Failed to create GLES 3 context: 0x%x", eglGetError());
        return false;
    }
    if (!eglMakeCurrent(mDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, mContext)) {
        ALOGW("Failed to make the context current: 0x%x", eglGetError());
        return false;
    }
    if (!hasExtension(reinterpret_cast<const char*>(glGetString(GL_EXTENSIONS)),
                      "GL_OES_EGL_image_external_essl3")) {
        ALOGW("Missing GL_OES_EGL_image_external_essl3");
        return false;
    }

    // Not exported to vendor modules by the libGLESv2 stub, like the other GLES 3 entry points.
    mDrawBuffers = reinterpret_cast<void (*)(GLsizei, const GLenum*)>(
            eglGetProcAddress("glDrawBuffers"));
    if (!mDrawBuffers) {
        ALOGW("Missing glDrawBuffers");
        return false;
    }
    mProgram = linkProgram(kFragmentShader);
    if (!mProgram) return false;
    mMaxLocation = glGetUniformLocation(mProgram, "uMax");
    glUseProgram(mProgram);
    glUniform1i(glGetUniformLocation(mProgram, "uSrc"), 0);
    glDisable(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_DITHER);

    if (glGetError() != GL_NO_ERROR) {
        ALOGW("GL error during setup");
        return false;
    }
    ALOGI("GPU RGBA to NV12 conversion enabled (%s)",
          reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
    return true;
}

GLConverter::~GLConverter() {
    if (mDisplay == EGL_NO_DISPLAY) return;
    if (mContext != EGL_NO_CONTEXT) {
        eglMakeCurrent(mDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, mContext);
        for (auto& [key, source] : mSources) destroySource(&source);
        for (auto& [key, target] : mTargets) destroyTarget(&target);
        if (mProgram) glDeleteProgram(mProgram);
        eglMakeCurrent(mDisplay, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(mDisplay, mContext);
    }
    // The display is shared by every user in the process, so it is not terminated.
}

void GLConverter::destroySource(Source* source) {
    if (source->texture) glDeleteTextures(1, &source->texture);
    if (source->image != EGL_NO_IMAGE_KHR) mDestroyImage(mDisplay, source->image);
    source->texture = 0;
    source->image = EGL_NO_IMAGE_KHR;
    source->buffer.clear();
}

void GLConverter::destroyTarget(Target* target) {
    if (target->framebuffer) glDeleteFramebuffers(1, &target->framebuffer);
    glDeleteTextures(kTargetImages, target->textures);
    for (EGLImageKHR image : target->images) {
        if (image != EGL_NO_IMAGE_KHR) mDestroyImage(mDisplay, image);
    }
    *target = Target();
}

GLConverter::Source* GLConverter::getSource(const C2ConstGraphicBlock& block) {
    native_handle_t* handle = UnwrapNativeCodec2GrallocHandle(block.handle());
    if (!handle) return nullptr;
    struct stat st;
    const bool ok = handle->numFds > 0 && fstat(handle->data[0], &st) == 0;
    const ino_t key = ok ? st.st_ino : 0;

    // Release sources the input surface stopped using.
    for (auto it = mSources.begin(); it != mSources.end();) {
        if (it->first != key && (mFrameCount - it->second.lastUse > kSourceIdleFrames ||
                                 mSources.size() > kMaxSources)) {
            destroySource(&it->second);
            it = mSources.erase(it);
        } else {
            ++it;
        }
    }

    if (!ok) {
        native_handle_delete(handle);
        return nullptr;
    }
    auto it = mSources.find(key);
    if (it != mSources.end()) {
        native_handle_delete(handle);
        it->second.lastUse = mFrameCount;
        return &it->second;
    }

    uint32_t width, height, format, stride, igbpSlot, generation;
    uint64_t usage, igbpId;
    _UnwrapNativeCodec2GrallocMetadata(block.handle(), &width, &height, &format, &usage, &stride,
                                       &generation, &igbpId, &igbpSlot);
    Source source;
    source.buffer = new GraphicBuffer(handle, GraphicBuffer::CLONE_HANDLE, width, height, format,
                                      1, usage, stride);
    native_handle_delete(handle);
    if (source.buffer->initCheck() != OK) {
        ALOGE("Failed to import the source buffer");
        return nullptr;
    }
    const EGLint attribs[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
    source.image = mCreateImage(
            mDisplay, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID,
            reinterpret_cast<EGLClientBuffer>(source.buffer->getNativeBuffer()), attribs);
    if (source.image == EGL_NO_IMAGE_KHR) {
        ALOGE("Failed to create the source EGLImage: 0x%x", eglGetError());
        return nullptr;
    }
    glGenTextures(1, &source.texture);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, source.texture);
    mImageTargetTexture(GL_TEXTURE_EXTERNAL_OES, source.image);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    if (glGetError() != GL_NO_ERROR) {
        ALOGE("Failed to bind the source EGLImage");
        destroySource(&source);
        return nullptr;
    }
    source.width = width;
    source.height = height;
    source.lastUse = mFrameCount;
    ALOGV("New source buffer %ux%u format %u", width, height, format);
    return &mSources.emplace(key, std::move(source)).first->second;
}

EGLImageKHR GLConverter::importPlane(int fd, uint32_t fourcc, int width, int height,
                                     uint32_t offset, uint32_t pitch) {
    const EGLint attribs[] = {EGL_WIDTH,
                              width,
                              EGL_HEIGHT,
                              height,
                              EGL_LINUX_DRM_FOURCC_EXT,
                              static_cast<EGLint>(fourcc),
                              EGL_DMA_BUF_PLANE0_FD_EXT,
                              fd,
                              EGL_DMA_BUF_PLANE0_OFFSET_EXT,
                              static_cast<EGLint>(offset),
                              EGL_DMA_BUF_PLANE0_PITCH_EXT,
                              static_cast<EGLint>(pitch),
                              EGL_NONE};
    return mCreateImage(mDisplay, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, attribs);
}

GLConverter::Target* GLConverter::getTarget(const std::shared_ptr<C2GraphicBlock>& block,
                                            const ui::Size& codedSize) {
    auto it = mTargets.find(block.get());
    if (it != mTargets.end()) return &it->second;

    // The plane offsets and pitches come from a CPU mapping of the block, done once.
    uint32_t offsetY, offsetUV, pitchY, pitchUV;
    {
        const C2GraphicView view = block->map().get();
        if (view.error() != C2_OK) return nullptr;
        const C2PlanarLayout layout = view.layout();
        const uint8_t* y = view.data()[C2PlanarLayout::PLANE_Y];
        const uint8_t* u = view.data()[C2PlanarLayout::PLANE_U];
        const uint8_t* v = view.data()[C2PlanarLayout::PLANE_V];
        if (layout.type != C2PlanarLayout::TYPE_YUV || v != u + 1 ||
            layout.planes[C2PlanarLayout::PLANE_U].colInc != 2 || u < y) {
            ALOGE("Destination block is not NV12");
            return nullptr;
        }
        offsetY = 0;
        offsetUV = static_cast<uint32_t>(u - y);
        pitchY = layout.planes[C2PlanarLayout::PLANE_Y].rowInc;
        pitchUV = layout.planes[C2PlanarLayout::PLANE_U].rowInc;
    }
    native_handle_t* handle = UnwrapNativeCodec2GrallocHandle(block->handle());
    if (!handle) return nullptr;
    if (handle->numFds < 1) {
        native_handle_delete(handle);
        return nullptr;
    }
    const int fd = handle->data[0];

    // Even luma lines, odd luma lines, chroma: GR88 images at chroma resolution.
    const int width = codedSize.width / 2;
    const int height = codedSize.height / 2;
    Target target;
    target.images[0] = importPlane(fd, kDrmFormatGR88, width, height, offsetY, pitchY * 2);
    target.images[1] =
            importPlane(fd, kDrmFormatGR88, width, height, offsetY + pitchY, pitchY * 2);
    target.images[2] = importPlane(fd, kDrmFormatGR88, width, height, offsetUV, pitchUV);
    native_handle_delete(handle);
    for (EGLImageKHR image : target.images) {
        if (image == EGL_NO_IMAGE_KHR) {
            ALOGE("Failed to import the destination planes: 0x%x", eglGetError());
            destroyTarget(&target);
            return nullptr;
        }
    }
    glGenTextures(kTargetImages, target.textures);
    glGenFramebuffers(1, &target.framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, target.framebuffer);
    GLenum attachments[kTargetImages];
    for (int i = 0; i < kTargetImages; ++i) {
        glBindTexture(GL_TEXTURE_2D, target.textures[i]);
        mImageTargetTexture(GL_TEXTURE_2D, target.images[i]);
        attachments[i] = GL_COLOR_ATTACHMENT0 + i;
        glFramebufferTexture2D(GL_FRAMEBUFFER, attachments[i], GL_TEXTURE_2D, target.textures[i],
                               0);
    }
    mDrawBuffers(kTargetImages, attachments);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        ALOGE("Destination planes are not renderable");
        destroyTarget(&target);
        return nullptr;
    }
    ALOGV("New destination block: UV offset %u, pitches %u/%u", offsetUV, pitchY, pitchUV);
    return &mTargets.emplace(block.get(), target).first->second;
}

bool GLConverter::convertToNV12(const C2ConstGraphicBlock& src,
                                const std::shared_ptr<C2GraphicBlock>& dst,
                                const ui::Size& visibleSize, const ui::Size& codedSize) {
    ATRACE_CALL();
    ++mFrameCount;
    C2Fence fence = src.fence();
    if (fence.valid() && fence.wait(1000000000LL) != C2_OK) {
        ALOGE("Source fence did not signal");
        return false;
    }

    Source* source = getSource(src);
    Target* target = source ? getTarget(dst, codedSize) : nullptr;
    if (!target) return false;

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, source->texture);

    glBindFramebuffer(GL_FRAMEBUFFER, target->framebuffer);
    glViewport(0, 0, (visibleSize.width + 1) / 2, (visibleSize.height + 1) / 2);
    glUseProgram(mProgram);
    glUniform2i(mMaxLocation, static_cast<GLint>(source->width) - 1,
                static_cast<GLint>(source->height) - 1);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    // The encoder reads the destination through its own dma-buf mapping without any fence, so
    // the GPU must be done before the block is handed over.
    glFinish();
    if (glGetError() != GL_NO_ERROR) {
        ALOGE("GL error during conversion");
        return false;
    }
    return true;
}

}  // namespace android
