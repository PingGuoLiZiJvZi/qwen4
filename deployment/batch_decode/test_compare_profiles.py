"""Keep fused old kernels and shared-expert shapes from misleading attribution."""
import unittest
from deployment.batch_decode.compare_profiles import category, is_peer_publish, is_peer_sum

class AttributionTests(unittest.TestCase):
    def test_old_hc_and_moe_superkernel_is_joint_scope(self):
        row={'name':'sk_1_full_model_start_static_kernel_TextGatedResidual_HASH_end_static_kernel_GroupedMatmul_HASH',
             'input_shapes':'N/A'}
        self.assertEqual(category(row),'HC_MoE_joint_fused_SuperKernel')
    def test_hc_nz_up_is_not_the_shared_expert_down(self):
        name='aclnnMatmulWeightNz_MatMulCommon_MatMulV2'
        self.assertEqual(category({'name':name,'input_shapes':'"2,256;512,16,16,16"'}),'HC_NZ_down_up_matmul')
        self.assertEqual(category({'name':name,'input_shapes':'"2,256;2048,256"'}),'other_projection_or_matmul')
    def test_tiled_peer_keeps_communication_attribution(self):
        for pub, reduction in (('_publish_kernel', '_sum_kernel'),
                               ('_publish_tiled_kernel', '_sum_tiled_kernel')):
            self.assertTrue(is_peer_publish(pub))
            self.assertTrue(is_peer_sum(reduction))
            self.assertEqual(category({'name': pub}), 'TP_SUM_device_tasks')
            self.assertEqual(category({'name': reduction}), 'TP_SUM_device_tasks')
        self.assertFalse(is_peer_publish('_sum_tiled_kernel'))
        self.assertFalse(is_peer_sum('_publish_tiled_kernel'))

    def test_projection_shape_matches_prior_and_native_replacement(self):
        prior={'name':'aclnnMatmulWeightNz_MatMulCommon_MatMulV2','input_shapes':'"2,2048;128,384,16,16"'}
        current={'name':'small_query_dense_0','input_shapes':'N/A'}
        self.assertEqual(category(prior),category(current))

if __name__=='__main__':unittest.main()
