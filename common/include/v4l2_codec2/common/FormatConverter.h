// Copyright 2019 The Chromium Authors. All rights reserved.
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE file.

#ifndef ANDROID_V4L2_CODEC2_COMMON_FORMAT_CONVERTER_H
#define ANDROID_V4L2_CODEC2_COMMON_FORMAT_CONVERTER_H

#include <atomic>
#include <condition_variable>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <thread>
#include <vector>

#include <C2Buffer.h>
#include <ui/Size.h>
#include <utils/StrongPointer.h>

#include <v4l2_codec2/common/VideoPixelFormat.h>

namespace android {

class GLConverter;
class GraphicBuffer;

// ImplDefinedToRGBXMap can provide the layout for RGB-backed IMPLEMENTATION_DEFINED format case,
// which will be failed to map by C2AllocationGralloc::map(). When the instance is created, it will
// own the GraphicBuffer wrapped from input block and lock it, to provide the address, offset, and
// rowInc information. The GraphicBuffer will be unlocked and released under destruction.
class ImplDefinedToRGBXMap {
public:
    ~ImplDefinedToRGBXMap();
    ImplDefinedToRGBXMap() = delete;

    static std::unique_ptr<ImplDefinedToRGBXMap> create(const C2ConstGraphicBlock& block);

    const uint8_t* addr() const { return mAddr; }
    int offset() const { return 0; }
    int rowInc() const { return mRowInc; }

private:
    ImplDefinedToRGBXMap(sp<GraphicBuffer> buf, uint8_t* addr, int rowInc);

    const sp<GraphicBuffer> mBuffer;
    const uint8_t* mAddr;
    const int mRowInc;
};

class FormatConverter {
public:
    ~FormatConverter();

    FormatConverter(const FormatConverter&) = delete;
    FormatConverter& operator=(const FormatConverter&) = delete;

    // Create FormatConverter instance and initialize it, nullptr will be returned on
    // initialization error.
    static std::unique_ptr<FormatConverter> create(VideoPixelFormat outFormat,
                                                   const ui::Size& visibleSize, uint32_t inputCount,
                                                   const ui::Size& codedSize);

    // Convert the |inputBlock| to the configured pixel format and return it as |convertedBlock|.
    // Returns the original block if no conversion is required.
    c2_status_t convertBlock(uint64_t frameIndex, const C2ConstGraphicBlock& inputBlock,
                             C2ConstGraphicBlock* convertedBlock);
    // Return the block ownership when VEA no longer needs it, or erase the zero-copy BlockEntry.
    c2_status_t returnBlock(uint64_t frameIndex);
    // Check if there is available block for conversion.
    bool isReady() const { return !mAvailableQueue.empty(); }

private:
    // The constant used by BlockEntry to indicate no frame is associated with the BlockEntry.
    static constexpr uint64_t kNoFrameAssociated = ~static_cast<uint64_t>(0);

    // There are 2 types of BlockEntry:
    // 1. If |mBlock| is an allocated graphic block (not nullptr). This BlockEntry is for
    //    conversion, and |mAssociatedFrameIndex| records the frame index of the input frame which
    //    is currently converted from. This is created on initialize() and released while
    //    FormatConverter is destroyed.
    // 2. If |mBlock| is nullptr. This BlockEntry is only used to record zero-copied frame index to
    //    |mAssociatedFrameIndex|. This is created on zero-copy is applied during convertBlock(),
    //    and released on returnBlock() in associated with returned frame index.
    struct BlockEntry {
        // Constructor of convertible entry.
        BlockEntry(std::shared_ptr<C2GraphicBlock> block) : mBlock(std::move(block)) {}
        // Constructir of zero-copy entry.
        BlockEntry(uint64_t frameIndex) : mAssociatedFrameIndex(frameIndex) {}

        std::shared_ptr<C2GraphicBlock> mBlock;
        uint64_t mAssociatedFrameIndex = kNoFrameAssociated;
    };

    FormatConverter() = default;

    // Initialize format converter. This pre-allocates a set of graphic blocks with |codedSize| and
    // |outFormat| for format conversion. This function should be called prior to other functions.
    c2_status_t initialize(VideoPixelFormat outFormat, const ui::Size& visibleSize,
                           uint32_t inputCount, const ui::Size& codedSize);

    // Allocate a set of graphic blocks with |mCodedSize| and |mOutFormat| for format conversion.
    c2_status_t allocateBuffers(uint32_t count);

    // Convert an ABGR frame to |mOutFormat| (NV12 or I420) on several threads. Each thread takes
    // bands of rows, copies them from the source mapping into its own cached scratch buffer and
    // converts from there, so the source is read exactly once with plain bulk copies.
    void convertABGR(const uint8_t* src, int srcStride, uint8_t* dstY, int dstStrideY,
                     uint8_t* dstU, int dstStrideU, uint8_t* dstV, int dstStrideV,
                     uint8_t* dstUV, int dstStrideUV);
    // Convert the rows of band |band| (see convertABGR()) using |scratch|.
    void convertABGRBand(int band, std::vector<uint8_t>* scratch);
    // Run |mBandJob| on the worker threads and the calling thread until all bands are done.
    void runBands();
    void workerLoop(size_t workerIndex);

    // Worker threads for convertABGR(), started on first use.
    std::vector<std::thread> mWorkers;
    std::mutex mWorkerLock;
    std::condition_variable mWorkerCv;
    std::condition_variable mDoneCv;
    uint64_t mJobGeneration = 0;  // Incremented for every frame handed to the workers.
    size_t mWorkersBusy = 0;
    bool mStopWorkers = false;
    std::atomic<int> mNextBand{0};
    int mBandCount = 0;
    std::vector<std::vector<uint8_t>> mScratch;  // One cached scratch buffer per thread.
    // Parameters of the frame being converted by convertABGR().
    struct {
        const uint8_t* src;
        int srcStride;
        uint8_t* dstY;
        int dstStrideY;
        uint8_t* dstU;
        int dstStrideU;
        uint8_t* dstV;
        int dstStrideV;
        uint8_t* dstUV;
        int dstStrideUV;
    } mBandJob;

    // The array of block entries.
    std::vector<std::unique_ptr<BlockEntry>> mGraphicBlocks;
    // The queue of recording the raw pointers of available graphic blocks. The consumed block will
    // be popped on convertBlock(), and returned block will be pushed on returnBlock().
    std::queue<BlockEntry*> mAvailableQueue;

    // GPU converter for RGBA input, created on the first RGBA frame. Null when the GPU path is
    // unavailable or failed, in which case RGBA frames are converted on the CPU.
    std::unique_ptr<GLConverter> mGLConverter;
    bool mGLConverterTried = false;

    // The output pixel format.
    VideoPixelFormat mOutFormat = VideoPixelFormat::UNKNOWN;
    // The video frame visible size.
    ui::Size mVisibleSize;
    // The video frame coded size.
    ui::Size mCodedSize;
};

}  // namespace android

#endif  // ANDROID_V4L2_CODEC2_COMMON_FORMAT_CONVERTER_H
