// SPDX-License-Identifier: BSD-3-Clause

#ifndef ANDROID_V4L2_CODEC2_COMMON_GL_CONVERTER_H
#define ANDROID_V4L2_CODEC2_COMMON_GL_CONVERTER_H

#include <sys/types.h>

#include <map>
#include <memory>

#include <C2Buffer.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <ui/Size.h>
#include <utils/StrongPointer.h>

namespace android {

class GraphicBuffer;

// Converts RGBA graphic blocks to NV12 on the GPU. The source is sampled through an EGLImage of
// the gralloc buffer, and the luma and chroma planes of the destination are rendered in one pass
// into GR88 images imported from its dma-buf. The CPU never touches the pixels, which matters when the
// source is a write-combined buffer the GPU rendered: CPU reads of those run at a fraction of the
// memory bandwidth.
//
// All methods, including the destructor, must be called on the thread that called create(); the
// EGL context stays current on that thread.
class GLConverter {
public:
    // Returns nullptr when EGL/GLES 3 or one of the needed extensions is unavailable.
    static std::unique_ptr<GLConverter> create();
    ~GLConverter();

    GLConverter(const GLConverter&) = delete;
    GLConverter& operator=(const GLConverter&) = delete;

    // Convert the top-left |visibleSize| pixels of the RGBA |src| into the NV12 |dst|, which must
    // be a block of |codedSize| that stays alive (and keeps its memory) while this converter
    // exists. Returns when the GPU has finished writing |dst|. Returns false on any failure, in
    // which case |dst| is left in an undefined state.
    bool convertToNV12(const C2ConstGraphicBlock& src, const std::shared_ptr<C2GraphicBlock>& dst,
                       const ui::Size& visibleSize, const ui::Size& codedSize);

private:
    struct Source {
        sp<GraphicBuffer> buffer;
        EGLImageKHR image = EGL_NO_IMAGE_KHR;
        GLuint texture = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t lastUse = 0;
    };
    static constexpr int kTargetImages = 3;
    struct Target {
        EGLImageKHR images[kTargetImages] = {EGL_NO_IMAGE_KHR, EGL_NO_IMAGE_KHR,
                                             EGL_NO_IMAGE_KHR};
        GLuint textures[kTargetImages] = {0, 0, 0};
        GLuint framebuffer = 0;
    };

    GLConverter() = default;
    bool initialize();
    Source* getSource(const C2ConstGraphicBlock& block);
    Target* getTarget(const std::shared_ptr<C2GraphicBlock>& block, const ui::Size& codedSize);
    EGLImageKHR importPlane(int fd, uint32_t fourcc, int width, int height, uint32_t offset,
                            uint32_t pitch);
    void destroySource(Source* source);
    void destroyTarget(Target* target);

    EGLDisplay mDisplay = EGL_NO_DISPLAY;
    EGLContext mContext = EGL_NO_CONTEXT;
    GLuint mProgram = 0;
    GLint mMaxLocation = -1;

    PFNEGLCREATEIMAGEKHRPROC mCreateImage = nullptr;
    PFNEGLDESTROYIMAGEKHRPROC mDestroyImage = nullptr;
    void (*mImageTargetTexture)(GLenum target, void* image) = nullptr;
    void (*mDrawBuffers)(GLsizei n, const GLenum* buffers) = nullptr;

    // Source images keyed by the inode of their dma-buf, which is unique while we hold the buffer.
    std::map<ino_t, Source> mSources;
    // Destination images keyed by the converter-owned block they render into.
    std::map<const C2GraphicBlock*, Target> mTargets;
    uint64_t mFrameCount = 0;
};

}  // namespace android

#endif  // ANDROID_V4L2_CODEC2_COMMON_GL_CONVERTER_H
