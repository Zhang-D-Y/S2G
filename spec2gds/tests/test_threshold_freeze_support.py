"""Portable evidence must preserve errors; clock selection uses golden data only."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from s2g import evidence_portable_v1 as portable,threshold_clock_v1 as clock
from s2g.common import GateError,digest


class FreezeSupport(unittest.TestCase):
    def test_paths_and_generated_vvp_symbols_are_portable(self):
        a=b'#!/tool/vvp\nS_0xabc .scope module, "tb";\nv0x123_0 .net "y", L_0x999;\nL_0x999 .functor BUF, C4<1>;\n"/tmp/one/a.v"\n'
        b=a.replace(b'/tmp/one',b'/tmp/two').replace(b'0xabc',b'0x555').replace(b'0x123',b'0x111').replace(b'0x999',b'0x222')
        self.assertEqual(portable.normalize(a,'.vvp','/tmp/one')[0],portable.normalize(b,'.vvp','/tmp/two')[0])
        changed=b.replace(b'C4<1>',b'C4<0>')
        self.assertNotEqual(portable.normalize(b,'.vvp','/tmp/two')[0],portable.normalize(changed,'.vvp','/tmp/two')[0])

    def test_normalization_preserves_named_values_aliasing_and_binary_data(self):
        text=b'S_0xabc .scope module, "user_0x123";\nv0x111_0 .net "a", L_0x222;\nv0x111_0 .net "b", L_0x222;\n'
        norm=portable.normalize(text,'.vvp','/tmp/one')[0]
        self.assertIn(b'"user_0x123"',norm)
        changed=text.replace(b'v0x111_0 .net "b"',b'v0x333_0 .net "b"')
        self.assertNotEqual(norm,portable.normalize(changed,'.vvp','/tmp/one')[0])
        binary=b'\0/tmp/one/0x123'
        self.assertEqual(portable.normalize(binary,'.odb','/tmp/one')[0],binary)
        sibling=b'/tmp/one-long/file /tmp/one/file'
        self.assertEqual(portable.normalize(sibling,'.log','/tmp/one')[0],b'/tmp/one-long/file <RUN>/file')

    def test_receipt_keeps_raw_hash_and_rejects_changes_or_foreign_files(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'x.log';p.write_text(str(root)+'/file\n')
            raw=digest(p);r=portable.receipt(root,{str(p):raw})
            self.assertEqual(r['artifacts']['x.log']['raw_sha256'],raw)
            p.write_text('changed')
            with self.assertRaises(GateError):portable.receipt(root,{str(p):raw})
            with self.assertRaises(GateError):portable.receipt(root/'other',{str(p):digest(p)})

    def test_clock_rule_ceil_and_two_margin_requirements(self):
        self.assertEqual(clock.select([44.0,43.99])['selected_period_ns'],7.6)
        self.assertTrue(clock.confirm(7.6,[1.59,1.6]))
        self.assertFalse(clock.confirm(7.6,[1.0,1.6]))
        self.assertEqual(clock.select([49.9])['selected_period_ns'],0.6)
        self.assertFalse(clock.confirm(.6,[.12]))
        self.assertTrue(clock.confirm(.6,[.5]))
        for x in ([None],[float('inf')],[]):
            with self.assertRaises(GateError):clock.select(x)


if __name__=='__main__':unittest.main()
