"""CPU-only tests for nested host events and uninstrumented gaps."""
import unittest
from deployment.batch_decode.host_trace import clipped_union_us,gaps

class HostWindowTests(unittest.TestCase):
    def test_nested_events_do_not_double_count(self):
        es=[{'name':'outer','start_us':-2,'end_us':5},{'name':'inner','start_us':1,'end_us':4},
            {'name':'later','start_us':7,'end_us':12}]
        self.assertEqual(clipped_union_us(es,0,10),8)
        self.assertEqual(gaps(es,0,10),[{'start_relative_us':5,'duration_us':2,'previous':'outer','next':'later'}])
    def test_empty_host_window_is_unattributed_not_zero(self):
        self.assertEqual(clipped_union_us([],0,10),0)
        self.assertEqual(gaps([],0,10)[0]['duration_us'],10)

if __name__=='__main__':unittest.main()
