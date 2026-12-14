
#ifndef HEADER_ACLRTLAUNCH_BGMV_EXPAND_BFLOAT16_T_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_BGMV_EXPAND_BFLOAT16_T_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_bgmv_expand_bfloat16_t(uint32_t numBlocks, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim);

inline uint32_t bgmv_expand_bfloat16_t(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim)
{
    (void)hold;
    return aclrtlaunch_bgmv_expand_bfloat16_t(numBlocks, stream, x, weight, indices, indicesSize, yIn, yOut, batchSize, numTokensPerCore, maxLoRARank, outputHiddenDim, sliceOffset, outputFullDim);
}

#endif

#ifndef HEADER_ACLRTLAUNCH_BGMV_EXPAND_HALF_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_BGMV_EXPAND_HALF_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_bgmv_expand_half(uint32_t numBlocks, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim);

inline uint32_t bgmv_expand_half(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim)
{
    (void)hold;
    return aclrtlaunch_bgmv_expand_half(numBlocks, stream, x, weight, indices, indicesSize, yIn, yOut, batchSize, numTokensPerCore, maxLoRARank, outputHiddenDim, sliceOffset, outputFullDim);
}

#endif

#ifndef HEADER_ACLRTLAUNCH_BGMV_SHRINK_BFLOAT16_T_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_BGMV_SHRINK_BFLOAT16_T_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_bgmv_shrink_bfloat16_t(uint32_t numBlocks, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale);

inline uint32_t bgmv_shrink_bfloat16_t(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale)
{
    (void)hold;
    return aclrtlaunch_bgmv_shrink_bfloat16_t(numBlocks, stream, x, weight, indices, indicesSize, y, batchSize, numTokensPerCore, inputHiddenDim, maxLoRARank, scale);
}

#endif

#ifndef HEADER_ACLRTLAUNCH_BGMV_SHRINK_HALF_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_BGMV_SHRINK_HALF_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_bgmv_shrink_half(uint32_t numBlocks, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale);

inline uint32_t bgmv_shrink_half(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* indices, uint32_t indicesSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale)
{
    (void)hold;
    return aclrtlaunch_bgmv_shrink_half(numBlocks, stream, x, weight, indices, indicesSize, y, batchSize, numTokensPerCore, inputHiddenDim, maxLoRARank, scale);
}

#endif

#ifndef HEADER_ACLRTLAUNCH_SGMV_EXPAND_BFLOAT16_T_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_SGMV_EXPAND_BFLOAT16_T_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_sgmv_expand_bfloat16_t(uint32_t numBlocks, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim);

inline uint32_t sgmv_expand_bfloat16_t(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim)
{
    (void)hold;
    return aclrtlaunch_sgmv_expand_bfloat16_t(numBlocks, stream, x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, yIn, yOut, batchSize, numTokensPerCore, maxLoRARank, outputHiddenDim, sliceOffset, outputFullDim);
}

#endif

#ifndef HEADER_ACLRTLAUNCH_SGMV_EXPAND_HALF_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_SGMV_EXPAND_HALF_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_sgmv_expand_half(uint32_t numBlocks, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim);

inline uint32_t sgmv_expand_half(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* yIn, void* yOut, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t maxLoRARank, uint32_t outputHiddenDim, uint32_t sliceOffset, uint32_t outputFullDim)
{
    (void)hold;
    return aclrtlaunch_sgmv_expand_half(numBlocks, stream, x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, yIn, yOut, batchSize, numTokensPerCore, maxLoRARank, outputHiddenDim, sliceOffset, outputFullDim);
}

#endif

#ifndef HEADER_ACLRTLAUNCH_SGMV_SHRINK_BFLOAT16_T_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_SGMV_SHRINK_BFLOAT16_T_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_sgmv_shrink_bfloat16_t(uint32_t numBlocks, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale);

inline uint32_t sgmv_shrink_bfloat16_t(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale)
{
    (void)hold;
    return aclrtlaunch_sgmv_shrink_bfloat16_t(numBlocks, stream, x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, numTokensPerCore, inputHiddenDim, maxLoRARank, scale);
}

#endif

#ifndef HEADER_ACLRTLAUNCH_SGMV_SHRINK_HALF_HKERNEL_H_
#define HEADER_ACLRTLAUNCH_SGMV_SHRINK_HALF_HKERNEL_H_



extern "C" uint32_t aclrtlaunch_sgmv_shrink_half(uint32_t numBlocks, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale);

inline uint32_t sgmv_shrink_half(uint32_t numBlocks, void* hold, void* stream, void* x, void* weight, void* loraIndices, uint32_t loraIndicesSize, void* seqLen, uint32_t seqLenSize, void* y, uint32_t batchSize, uint32_t numTokensPerCore, uint32_t inputHiddenDim, uint32_t maxLoRARank, float scale)
{
    (void)hold;
    return aclrtlaunch_sgmv_shrink_half(numBlocks, stream, x, weight, loraIndices, loraIndicesSize, seqLen, seqLenSize, y, batchSize, numTokensPerCore, inputHiddenDim, maxLoRARank, scale);
}

#endif
