import unittest
from unittest.mock import MagicMock

from local_gpu import select_gpu


class DeviceTests(unittest.TestCase):
    def setUp(self):
        self.t = MagicMock()
        self.t.cuda.current_device.return_value = 1
        self.t.cuda.get_device_name.return_value = "Test GPU"
        probe = self.t.ones.return_value
        probe.__matmul__.return_value.__getitem__.return_value.item.return_value = 8

    def test_cuda(self):
        for supported, dtype in [(True, self.t.bfloat16), (False, self.t.float16)]:
            self.t.cuda.is_bf16_supported.return_value = supported
            self.assertEqual(select_gpu(self.t), ("cuda:1", dtype))
            self.t.ones.assert_called_with((8, 8), device="cuda:1", dtype=dtype)

    def test_mps(self):
        self.t.cuda.is_available.return_value = False
        self.assertEqual(select_gpu(self.t), ("mps", self.t.float32))

    def test_unavailable(self):
        self.t.cuda.is_available.return_value = False
        self.t.backends.mps.is_available.return_value = False
        self.t.__version__ = "test"
        with self.assertRaisesRegex(RuntimeError, "No usable GPU"):
            select_gpu(self.t)
