import queue
import unittest
from types import SimpleNamespace
from strategy.decode_worker import Engine, QueueStrategy, RequestBusy, Q
from model.paging import PageTable


class AdmissionTest(unittest.TestCase):
    def test_admission(self):
        eng = object.__new__(Engine)
        eng._scheduler_live = lambda: None
        eng.row_cap = Q + 10
        q = QueueStrategy(eng, queue.Queue())
        for args in [([], 2), ([False], 2), ([129280], 2), ([129264], 2), ([2], 0),
                     ([1], 2, 0.1), ([1]*10, 2), ([1], 2, 1, None, -1)]:
            with self.assertRaises(ValueError):
                q.query(*args)
        self.assertTrue(q.jobs.empty())
        prompt = [7, 8]
        out = q.query(prompt, 100)
        prompt.clear()
        job = q.jobs.get_nowait()
        self.assertEqual((job.tokens, job.limit), ([7, 8], 8))
        eng.past = SimpleNamespace(page_tokens=8, pt=SimpleNamespace(n_pages=2))
        eng.reservations = {99:1}
        with self.assertRaises(RequestBusy):
            eng.admit(job)
        self.assertTrue(out.cancel_handle.cancel())
        self.assertTrue(job.out.cancel_handle.flag.is_set())

    def test_fragment(self):
        pt = PageTable(4, 1024, 9, 256)
        pt.ensure(0, 256)
        pt.ensure(1, 256)
        pt.ensure(0, 768)
        pt.tag_prefix(0, [11, 22, 33])
        pt.release(1)
        self.assertEqual(pt.restore_plan(2, [11, 22, 33]), (0, 0, 1, 1))
        pt.ensure(2, 256)
        pt.tag_prefix(2, [11])
        pt.release(2)
        self.assertEqual(pt.restore_plan(2, [11, 22, 33]), (256, 2, 4, 2))
        self.assertEqual(pt.restore_plan(2, [11, 22, 99]), (256, 2, 4, 1))
        pt.ensure(2, 256)
        self.assertEqual(pt.restore_plan(2, [11, 22, 33]), (0, 0, 0, 0))
