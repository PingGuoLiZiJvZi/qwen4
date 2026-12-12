"""Regression tests for misleading shape and fused-op attribution."""
import unittest
from deployment.batch_decode.detail_main import classify, family

class LedgerAttributionTests(unittest.TestCase):
    def test_opaque_hc_and_moe_is_not_split(self):
        name='sk_1_full_model_start_static_kernel_TextGatedResidual_'+'a'*64+'_end_static_kernel_GroupedMatmul_'+'b'*64
        self.assertEqual(classify({'name':name}), 'HC_MoE_joint_opaque_SK')
        self.assertEqual(family(name),'SuperKernel[TextGatedResidual -> GroupedMatmul]')
    def test_shared_expert_down_not_hc(self):
        name='aclnnMatmulWeightNz_MatMulCommon_MatMulV2'
        self.assertEqual(classify({'name':name,'input_shapes':'"4,256;2048,256"'}),'MoE_shared_expert_projections')
        self.assertEqual(classify({'name':name,'input_shapes':'"4,256;512,16,16,16"'}),'HC_down_up_projection')
    def test_tiled_peer_counted_as_communication(self):
        for name in ('_publish_tiled_kernel','_sum_tiled_kernel','hcom_allReduce__503_5_1'):
            self.assertEqual(classify({'name':name}),'TP_SUM_tasks')
    def test_gdn_and_qsa_owners_remain_distinct(self):
        self.assertEqual(classify({'name':'fused_gdn_projection_prepare_kernel'}),'GDN_conv_recurrent_norm_prepare')
        self.assertEqual(classify({'name':'_prepare_qsa_gbsa_rows_kernel'}),'QSA_norm_rope_pack_store')
        self.assertEqual(classify({'name':'aclnnMatmul_MatMulCommon_MatMulV2','input_shapes':'"4,2048;32,2048"'}),'GDN_conv_recurrent_norm_prepare')

    def test_joint_projection_does_not_become_recurrent_work(self):
        self.assertEqual(classify({'name':'qwen4_gdn_input_pair_21_0'}),'GDN_joint_input_projections')
    def test_independent_main_and_indexer_are_qsa_work(self):
        for name in ('qwen4_independent_batch_main_prepare_0','qwen4_decode_indexer_norm_rows_0'):
            self.assertEqual(classify({'name':name}),'QSA_norm_rope_pack_store')
    def test_integer_selection_tail_keeps_its_family(self):
        self.assertEqual(classify({'name':'qsa_independent_rows_tail_0'}),'QSA_selection_and_prepared_rows')
    def test_independent_unpermute_keeps_its_family(self):
        self.assertEqual(classify({'name':'independent_rows_unpermute_0'}),'MoE_routed_combine_permute')
    def test_b8_shared_tail_keeps_its_family(self):
        self.assertEqual(classify({'name':'b8_shared_gate_tail_32_0'}),'MoE_shared_gate_tail')

if __name__=='__main__':unittest.main()
