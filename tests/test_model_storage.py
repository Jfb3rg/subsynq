import os
from pathlib import Path
import tempfile
from unittest import TestCase
from unittest.mock import patch
import model_storage
import models_card


class ModelStorageTests(TestCase):
    def test_real_files_in_all_model_folders_count_once_despite_links_and_cycles(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);root=base/'models';root.mkdir()
            blob=root/'weights.bin';blob.write_bytes(b'x'*100)
            os.link(blob,root/'same-weight.bin')
            (root/'snapshot-weight.bin').symlink_to(blob)
            (root/'loop').symlink_to(root,target_is_directory=True)
            outside=base/'outside.bin';outside.write_bytes(b'x'*500)
            (root/'external.bin').symlink_to(outside)
            (root/'broken.bin').symlink_to(base/'missing')
            for name,size in [('paused',30),('obsolete',20)]:
                p=root/name;p.mkdir();(p/'model.bin').write_bytes(b'x'*size)
            before={p:p.stat().st_mtime_ns for p in (blob,root/'paused/model.bin',root/'obsolete/model.bin')}
            self.assertEqual(model_storage.scan_bytes(root),150)
            self.assertEqual({p:p.stat().st_mtime_ns for p in before},before)

    def test_missing_or_unreadable_tree_has_no_misleading_partial_total(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(model_storage.scan_bytes(Path(folder)/'missing'))
            self.assertEqual(model_storage.scan_bytes(folder),0)
            with patch.object(model_storage.os,'scandir',side_effect=PermissionError):
                self.assertIsNone(model_storage.scan_bytes(folder))

    def test_cache_reuses_scan_then_refreshes_without_writing_any_snapshot(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(model_storage,'_cached',None), \
                patch.object(model_storage.time,'monotonic',side_effect=[100.,101.,161.]), \
                patch.object(model_storage,'scan_bytes',wraps=model_storage.scan_bytes) as scan:
            p=Path(folder)/'weight';p.write_bytes(b'x'*10)
            self.assertEqual(model_storage.used_bytes(folder),10)
            p.write_bytes(b'x'*20)
            self.assertEqual(model_storage.used_bytes(folder),10)
            self.assertEqual(model_storage.used_bytes(folder),20)
            self.assertEqual(scan.call_count,2)
            self.assertEqual(list(Path(folder).iterdir()),[p])

    def test_decimal_gb_and_swedish_english_formatting_are_explicit(self):
        with patch.object(model_storage,'used_bytes',return_value=1_500_000_000):
            swedish=models_card.render_storage_summary('sv');english=models_card.render_storage_summary('en')
        self.assertIn('1,5 <span>GB</span>',swedish)
        self.assertIn('1.5 <span>GB</span>',english)
        self.assertIn('Delade filer räknas en gång',swedish)
        self.assertNotIn('GiB',swedish)

    def test_failed_measurement_never_becomes_a_zero_gb_claim(self):
        with patch.object(model_storage,'used_bytes',return_value=None):
            html=models_card.render_storage_summary()
        self.assertIn('Kan inte beräknas just nu',html);self.assertNotIn('0,0',html)

    def test_summary_sits_before_function_groups_without_changing_model_pause_controls(self):
        with patch.object(model_storage,'used_bytes',return_value=86_700_000_000), \
                patch.dict('os.environ',{'SUBSYNQ_PIPELINE':'standard'}):
            html=models_card.render_models_page({'models':[{'id':'whisper-hindi','name':'Hindi','state':'present'}]},'token')
        self.assertLess(html.index("class='model-storage'"),html.index("class='model-groups'"))
        self.assertIn('86,7 <span>GB</span>',html)
        self.assertEqual(html.count("action='/models/pause'"),2)
