#pragma once
// Exact installed-host-tiler result for retained M3 / pool=32. CPU model only.
// totalKvTokens=4096 is not read by the BF16 paged regular implementation.
#include "../qwen4_gbsa/candidate-source/kernel_common.hpp"
__aicore__ constexpr GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData R107M3Tiling() {
    GenericBlockSparseAttn::GenericBlockSparseAttentionTilingData t{};
    t.batch = 1ULL;
    t.numHeads = 8ULL;
    t.kvHeads = 1ULL;
    t.embeddingSize = 256ULL;
    t.blockShapeX = 1ULL;
    t.blockShapeY = 4ULL;
    t.blockSize = 128ULL;
    t.topK = 512ULL;
    t.qBlockNum = 3ULL;
    t.maxBlocksPerBatch = 260ULL;
    t.scaleValue = 0.0625f;
    t.mm1OutSize = 31457280ULL;
    t.smOnlineOutSize = 15728640ULL;
    t.mm2OutSize = 31457280ULL;
    t.updateSize = 31457280ULL;
    t.workSpaceSize = 127075840ULL;
    t.tilingKey = 9200001071023222ULL;
    t.groupSize = 8ULL;
    t.kStride0 = 65536ULL;
    t.vStride0 = 65536ULL;
    t.fdStaticEnabled = 1ULL;
    t.fdLseSubStride = 8ULL;
    t.fdPartialCapacity = 24ULL;
    t.fdPartialLseOffset = 110100480ULL;
    t.fdPartialOOffset = 110102016ULL;
    t.residualBlockMode = 1ULL;
    t.isConsistentTopk = 0ULL;
    t.totalQTokens = 3ULL;
    t.totalKvTokens = 4096ULL;
    t.baseTileInfo.qBaseTile = 128ULL;
    t.baseTileInfo.kvBaseTile = 512ULL;
    t.mmPhaseL1TileInfo.mm1L1TileM = 128ULL;
    t.mmPhaseL1TileInfo.mm1L1TileN = 128ULL;
    t.mmPhaseL1TileInfo.mm1L1TileKLeft = 128ULL;
    t.mmPhaseL1TileInfo.mm1L1TileKRight = 128ULL;
    t.mmPhaseL1TileInfo.mm2L1TileM = 128ULL;
    t.mmPhaseL1TileInfo.mm2L1TileN = 128ULL;
    t.mmPhaseL1TileInfo.mm2L1TileKLeft = 128ULL;
    t.mmPhaseL1TileInfo.mm2L1TileKRight = 128ULL;
    t.mmPhaseL1TileInfo.qL1BufNum = 1ULL;
    t.mmPhaseL1TileInfo.kL1BufNum = 1ULL;
    t.mmPhaseL1TileInfo.vL1BufNum = 1ULL;
    t.mmPhaseL1TileInfo.pL1BufNum = 3ULL;
    t.kvOffsetInfoOffset = 0ULL;
    t.kvOffsetTileWords = 0ULL;
    t.qSeqCapacity = 0ULL;
    t.kvSeqCapacity = 0ULL;
    t.maskType = 1ULL;
    t.qLayout = 0ULL;
    t.kvLayout = 0ULL;
    t.unionIoPackOffset = 0ULL;
    t.unionIoPackORowStride = 0ULL;
    t.kScaleStride0 = 0ULL;
    t.vScaleStride0 = 0ULL;
    t.log2Cx = 0.0f;
    t.log2CxCeil = 0.0f;
    t.returnSoftmaxLse = 0ULL;
    return t;
}
#define GET_TILING_DATA_WITH_STRUCT(T, NAME, PTR) const T NAME = R107M3Tiling()
