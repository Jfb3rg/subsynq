from pipeline_profiles import classic_pipeline
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import language_packs
import model_manager as mm
import models_card
import server
from model_manager import Catalogue, ModelManager, ModelSpec, enabled_packs, parse_catalogue, set_language, set_pack

SHIPPED = Path(mm.__file__).with_name("models.json")
CORE = {"large-v3", "large-v2", "Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ForcedAligner-0.6B", "silero_vad_v6.onnx", "speechbrain/lang-id-voxlingua107-ecapa"}
PACKS = {"sv": {"KBLab/kb-whisper-large"}, "no": {"NbAiLab/nb-whisper-large"}, "en": {"nvidia/parakeet-tdt-0.6b-v2"},
         "fr": {"bofenghuang/whisper-large-v3-french"}, "it": {"fuzziness/whisper-large-v3-it-cv16-ct2"}, "de": {"primeline/whisper-large-v3-german"},
         "es": {"HiTZ/whisper-large-v3-es", "carlosdanielhernandezmena/wav2vec2-large-xlsr-53-spanish-ep5-944h"},
         "ja": {"kotoba-tech/kotoba-whisper-v2.0-faster"}, "da": {"pluttodk/roest-v3-whisper-1.5b-ct2"}, "ru": {"Ash8181/whisper-large-v3-russian-ct2"},
         "ta": {"lemuralabs/tamil-asr-qwen3", "Harveenchadha/vakyansh-wav2vec2-tamil-tam-250"}, "hi": {"vasista22/whisper-hindi-large-v2"},
         "zh/yue": {"FunAudioLLM/SenseVoiceSmall"}}


def spec(name, optional=False, language=""):
    return ModelSpec(name, "fake", name, f"Modell {name}", 1.0, "worker", optional=optional, language=language)


class FakeBackend:
    def __init__(self, present=()):
        self.present, self.downloads, self.removed = set(present), [], []

    def is_present(self, spec_):
        return spec_.name in self.present

    def download(self, spec_, report):
        self.downloads.append(spec_.name)
        self.present.add(spec_.name)

    def remove(self, spec_):
        self.removed.append(spec_.name)
        self.present.discard(spec_.name)


class ShippedCatalogueTests(unittest.TestCase):
    def specs(self, experiment="standard"):
        with mock.patch.dict(os.environ, {"SUBSYNQ_PIPELINE": experiment}):
            return parse_catalogue(json.loads(SHIPPED.read_text(encoding="utf-8")))

    def test_every_language_reader_is_an_optional_pack_with_its_language(self):
        for experiment in ("standard", ""):
            with self.subTest(experiment=experiment):
                packs = {}
                for item in self.specs(experiment):
                    if item.optional:
                        packs.setdefault(item.language, set()).add(item.name)
                self.assertEqual(packs, PACKS)

    def test_the_core_is_always_installed(self):
        required = {item.name for item in self.specs() if not item.optional}
        self.assertTrue(CORE <= required, CORE - required)
        self.assertFalse(required & set().union(*PACKS.values()))

    def test_swedish_and_norwegian_are_no_longer_forced_on_in_standard(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, {"SUBSYNQ_PIPELINE": "standard"}):
            self.assertEqual(enabled_packs(folder), set())
            self.assertEqual(mm.required_language_models(), frozenset())


class LanguageSwitchTests(unittest.TestCase):
    SPECS = [spec("core"), spec("es-1", True, "es"), spec("es-2", True, "es"), spec("fr", True, "fr"), spec("zh", True, "zh/yue")]

    def test_switching_a_language_switches_all_of_its_models(self):
        with tempfile.TemporaryDirectory() as folder:
            set_language(folder, "es", True, self.SPECS)
            self.assertEqual(enabled_packs(folder), {"es-1", "es-2"})
            set_language(folder, "fr", True, self.SPECS)
            set_language(folder, "es", False, self.SPECS)
            self.assertEqual(enabled_packs(folder), {"fr"})

    def test_a_shared_code_like_chinese_and_cantonese_is_one_language(self):
        with tempfile.TemporaryDirectory() as folder:
            set_language(folder, "zh/yue", True, self.SPECS)
            self.assertEqual(enabled_packs(folder), {"zh"})

    def test_an_unknown_language_or_a_core_model_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            for language in ("pt", "", "core"):
                with self.subTest(language=language), self.assertRaises(ValueError):
                    set_language(folder, language, True, self.SPECS)
            self.assertEqual(enabled_packs(folder), set())

    def test_switching_keeps_the_record_of_what_was_seen(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "language-packs.json").write_text(json.dumps({"enabled": ["fr"], "known": ["fr", "es-1"]}))
            set_pack(folder, "es-1", True)
            data = json.loads(Path(folder, "language-packs.json").read_text())
            self.assertEqual((sorted(data["enabled"]), sorted(data["known"])), (["es-1", "fr"], ["es-1", "fr"]))


class MigrationTests(unittest.TestCase):
    def manager(self, backend, folder, catalogue):
        return ModelManager(lambda: Catalogue(list(catalogue), Path(folder) / "models.json", []), {"fake": backend}, folder, folder,
                            free_bytes=lambda: 10 ** 12, sleep=lambda seconds: None, log=lambda message: None)

    def test_an_installed_reader_that_becomes_optional_stays_on(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = FakeBackend(present={"core", "fr"})
            self.manager(backend, folder, [spec("core"), spec("fr")]).run_once()
            self.manager(backend, folder, [spec("core"), spec("fr", True, "fr"), spec("de", True, "de")]).run_once()
            self.assertEqual(enabled_packs(folder), {"fr"})
            self.assertEqual(backend.downloads, [])

    def test_a_reader_the_user_switched_off_stays_off_after_a_restart(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = FakeBackend(present={"core", "fr"})
            self.manager(backend, folder, [spec("core"), spec("fr")]).run_once()
            catalogue = [spec("core"), spec("fr", True, "fr")]
            self.manager(backend, folder, catalogue).run_once()
            set_language(folder, "fr", False, catalogue)
            self.manager(backend, folder, catalogue).run_once()
            self.assertEqual(enabled_packs(folder), set())

    def test_a_new_installation_starts_with_no_language_switched_on(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = FakeBackend(present={"core"})
            self.assertTrue(self.manager(backend, folder, [spec("core"), spec("fr", True, "fr"), spec("en", True, "en")]).run_once())
            self.assertEqual((enabled_packs(folder), backend.downloads), (set(), []))


class ReadyLanguageTests(unittest.TestCase):
    STATUS = {"models": [
        {"id": "core", "name": "large-v3", "state": "present", "enabled": True},
        {"id": "es-1", "name": "HiTZ", "optional": True, "language": "es", "state": "present", "enabled": True},
        {"id": "es-2", "name": "CTC", "optional": True, "language": "es", "state": "pending", "enabled": True},
        {"id": "fr", "name": "fr", "optional": True, "language": "fr", "state": "present", "enabled": True},
        {"id": "de", "name": "de", "optional": True, "language": "de", "state": "present", "enabled": False},
        {"id": "zh", "name": "sv", "optional": True, "language": "zh/yue", "state": "present", "enabled": True}]}

    def test_a_language_is_ready_only_when_all_its_models_are_on_and_on_the_disk(self):
        self.assertTrue(language_packs.ready("fr", self.STATUS, "cpu"))
        self.assertFalse(language_packs.ready("es", self.STATUS, "cpu"))
        self.assertFalse(language_packs.ready("de", self.STATUS, "cpu"))
        self.assertTrue(language_packs.ready("yue", self.STATUS, "cpu"))
        self.assertTrue(language_packs.ready("zh", self.STATUS, "cpu"))

    def test_a_rented_server_downloads_what_is_switched_on_so_only_the_switch_counts_there(self):
        self.assertTrue(language_packs.ready("es", self.STATUS, "cloud-vast"))
        self.assertFalse(language_packs.ready("de", self.STATUS, "cloud-vast"))

    def test_a_language_with_no_pack_at_all_is_not_a_pack_question(self):
        self.assertIsNone(language_packs.ready("it", self.STATUS, "cpu"))
        self.assertIsNone(language_packs.ready("fr", {"models": []}, "cpu"))

    def test_a_missing_or_broken_file_does_not_authorize_pack_use(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertFalse(language_packs.ready("fr", language_packs.load(folder), "cpu"))
            Path(folder, "models-status.json").write_text("{trasig")
            self.assertFalse(language_packs.ready("fr", language_packs.load(folder), "cpu"))
            Path(folder, "models.json").write_text(json.dumps(self.STATUS))
            Path(folder, "models-status.json").write_text(json.dumps(self.STATUS))
            self.assertTrue(language_packs.ready("fr", language_packs.load(folder), "cpu"))


def page_status():
    return {"models": [
        {"id": "core", "label": "Whisper large-v3", "name": "large-v3", "kind": "faster-whisper", "used_by": "worker", "size_gb": 2.9, "state": "present", "enabled": True},
        {"id": "whisper-spanish", "label": "HiTZ Whisper large-v3 (spanska)", "name": "HiTZ/whisper-large-v3-es", "kind": "hf-files", "size_gb": 3.1,
         "state": "present", "optional": True, "language": "es", "enabled": True},
        {"id": "ctc-spanish-mx", "label": "CIEMPIESS/UNAM (mexikansk spanska)", "name": "carlos/mx", "kind": "hf-files", "size_gb": 1.262,
         "state": "present", "optional": True, "language": "es", "enabled": True},
        {"id": "whisper-french", "label": "Whisper large-v3 French (franska)", "name": "bofenghuang/fr", "kind": "hf-files", "size_gb": 3.1,
         "state": "present", "optional": True, "language": "fr", "enabled": False},
        {"id": "kotoba-japanese", "label": "Kotoba Whisper v2 (japanska)", "name": "kotoba/ja", "kind": "hf-files", "size_gb": 1.52,
         "state": "pending", "optional": True, "language": "ja", "enabled": False}]}


class StandardPageOrderTests(unittest.TestCase):
    def status(self):
        rows = [("whisper-large-v3", "Whisper large-v3", False, "", True, "present"), ("silero-vad", "Silero VAD", False, "", True, "present"),
                ("qwen3-asr", "Qwen3-ASR 1.7B", False, "", True, "present"),
                ("parakeet-english-v2", "Parakeet TDT v2 (engelska)", True, "en", True, "present"),
                ("whisper-french", "Whisper large-v3 French (franska)", True, "fr", False, "present"),
                ("whisper-spanish", "HiTZ Whisper large-v3 (spanska)", True, "es", True, "present"),
                ("ctc-spanish-mx", "CIEMPIESS/UNAM (mexikansk spanska)", True, "es", True, "present"),
                ("kotoba-japanese", "Kotoba Whisper v2 (japanska)", True, "ja", False, "pending"),
                ("qwen3-aligner", "Qwen3-ForcedAligner 0.6B", False, "", True, "present"),
                ("ctc-tamil-aligner", "Vakyansh CTC (tamilens ordtider)", True, "ta", True, "present"),
                ("gemma-review", "Gemma 4 12B", False, "", True, "present")]
        return {"models": [{"id": i, "label": label, "name": i + "-repo", "kind": "hf-files", "size_gb": 1.0, "optional": optional, "language": language,
                            "enabled": enabled, "state": state} for i, label, optional, language, enabled, state in rows]}

    def page(self):
        with mock.patch.dict(os.environ, {"SUBSYNQ_PIPELINE": "standard"}):
            return models_card.render_models_page(self.status(), "tok", "sv")

    def test_every_model_is_in_the_function_table_in_its_old_place(self):
        page = self.page()
        table = page[page.index("<table class='models-table'>"):page.index("</table>")]
        order = [label for label in ("Whisper large-v3", "Silero VAD", "Qwen3-ASR 1.7B", "Parakeet TDT v2", "Whisper large-v3 French", "HiTZ Whisper",
                                     "CIEMPIESS/UNAM", "Kotoba Whisper", "Qwen3-ForcedAligner", "Vakyansh CTC", "Gemma 4 12B")]
        positions = [table.index(label) for label in order]
        self.assertEqual(positions, sorted(positions))
        asr = table.index(models_card.t("models_group_asr", "sv"))
        timing = table.index(models_card.t("models_group_timing", "sv"))
        self.assertTrue(asr < table.index("Parakeet TDT v2") < timing < table.index("Vakyansh CTC"))

    def test_no_separate_language_card_in_pipeline(self):
        self.assertNotIn(models_card.t("models_packs_heading", "sv"), self.page())

    def test_a_language_reader_switches_its_language_in_its_own_row(self):
        table = self.page()
        table = table[table.index("<table class='models-table'>"):table.index("</table>")]
        rows = {row.split("</td>")[0]: row for row in table.split("<tr><td>")[1:]}
        french = next(row for key, row in rows.items() if "French" in key)
        self.assertIn("name='language' value='fr'", french)
        self.assertIn("name='enabled' value='1'", french)
        self.assertIn("av (ligger kvar på disken)", french)
        self.assertIn("Ta bort från disken", french)
        spanish = [row for key, row in rows.items() if "spanska" in key]
        self.assertEqual(len(spanish), 2)
        self.assertTrue(all("name='language' value='es'" in row and "name='enabled' value='0'" in row for row in spanish))
        japanese = next(row for key, row in rows.items() if "Kotoba" in key)
        self.assertNotIn("Ta bort från disken", japanese)
        core = next(row for key, row in rows.items() if key.startswith("Whisper large-v3<br>"))
        self.assertNotIn("name='language'", core)
        self.assertIn("/models/pause", core)

    def test_the_buttons_of_a_model_sit_side_by_side_and_wrap_only_when_they_must(self):
        with mock.patch.dict(os.environ, {"SUBSYNQ_PIPELINE": "standard"}):
            cards = models_card.render_model_groups(self.status()["models"], "sv", True, "tok")
            table = models_card.render_models_page(self.status(), "tok", "sv")
        for html in (cards, table):
            french = html[html.index("Whisper large-v3 French"):]
            actions = french[french.index("<div class='mactions'>"):]
            actions = actions[:actions.index("</div>")]
            self.assertIn("/models/pause", actions)
            self.assertIn("name='language' value='fr'", actions)
            self.assertIn("Ta bort från disken", actions)
        css = Path(models_card.__file__).with_name("index.html").read_text(encoding="utf-8")
        rule = css[css.index(".mactions"):]
        rule = rule[:rule.index("}")]
        self.assertIn("display: flex", rule)
        self.assertIn("flex-wrap: wrap", rule)

    def test_the_card_view_has_the_same_switch(self):
        with mock.patch.dict(os.environ, {"SUBSYNQ_PIPELINE": "standard"}):
            cards = models_card.render_model_groups(self.status()["models"], "sv", True, "tok")
        self.assertIn("name='language' value='fr'", cards)


class SwitchFileWinsTests(unittest.TestCase):
    def write(self, folder, enabled, status=None):
        Path(folder, "language-packs.json").write_text(json.dumps({"enabled": enabled}))
        Path(folder, "models.json").write_text(json.dumps(status or ReadyLanguageTests.STATUS))
        Path(folder, "models-status.json").write_text(json.dumps(status or ReadyLanguageTests.STATUS))

    def test_the_pipeline_follows_the_switch_not_an_old_status(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write(folder, ["de", "es-1", "es-2", "zh"])
            status = language_packs.load(folder)
            self.assertFalse(language_packs.ready("fr", status, "cpu"))
            self.assertTrue(language_packs.ready("de", status, "cpu"))

    def test_the_page_follows_the_switch_too(self):
        with tempfile.TemporaryDirectory() as folder:
            self.write(folder, ["de"])
            models = {m["id"]: m for m in models_card.load_status(folder)["models"]}
            self.assertEqual((models["fr"]["enabled"], models["de"]["enabled"], models["core"]["enabled"]), (False, True, True))

    def test_without_a_switch_file_the_status_is_used_as_it_is(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "models.json").write_text(json.dumps(ReadyLanguageTests.STATUS))
            Path(folder, "models-status.json").write_text(json.dumps(ReadyLanguageTests.STATUS))
            self.assertTrue(language_packs.ready("fr", language_packs.load(folder), "cpu"))


class PageTests(unittest.TestCase):
    def test_one_block_per_language_with_its_models_and_total_size(self):
        html = models_card.render_language_packs(page_status(), "tok", "sv")
        self.assertEqual(html.count("class='language-pack'"), 3)
        spanish = html[html.index("Spanska"):html.index("Franska") if html.index("Franska") > html.index("Spanska") else len(html)]
        self.assertIn("HiTZ Whisper large-v3 (spanska)", spanish)
        self.assertIn("CIEMPIESS/UNAM (mexikansk spanska)", spanish)
        self.assertIn("4.4 GB", spanish)

    def test_a_language_switches_on_and_off_as_a_whole(self):
        html = models_card.render_language_packs(page_status(), "tok", "sv")
        self.assertIn("name='language' value='es'", html)
        self.assertIn("name='language' value='fr'", html)
        self.assertNotIn("name='id'", html)

    def test_a_language_that_is_off_but_on_the_disk_can_be_removed_as_a_whole(self):
        html = models_card.render_language_packs(page_status(), "tok", "sv")
        french = html[html.index("Franska"):]
        french = french[:french.index("class='language-pack'")] if "class='language-pack'" in french else french
        self.assertIn("name='key' value='hf-files|bofenghuang/fr'", french)
        self.assertIn("Ta bort från disken", french)
        japanese = html[html.index("Japanska"):]
        self.assertNotIn("Ta bort från disken", japanese)

    def test_the_card_says_what_happens_to_a_language_that_is_off(self):
        html = models_card.render_language_packs(page_status(), "tok", "sv")
        self.assertIn("Whisper large-v3", html)
        self.assertIn("osäker", html)

    @classic_pipeline
    def test_the_main_table_holds_only_the_core(self):
        page = models_card.render_models_page(page_status(), "tok")
        main = page.split(models_card.t("models_packs_heading", "sv"))[0]
        self.assertIn("Whisper large-v3", main)
        self.assertNotIn("Kotoba", main)


class PreparationToolTests(unittest.TestCase):
    def test_an_existing_pipeline_list_gets_its_language_readers_made_optional_once(self):
        import importlib.util
        tool = next((path for path in (Path('/tools/prepare_catalogue.py'), Path(__file__).resolve().parents[1] / 'tools' / 'prepare_catalogue.py') if path.is_file()), None)
        if tool is None:
            self.skipTest('tools/ is not mounted here')
        loader = importlib.util.spec_from_file_location('prepare_catalogue_choice', tool)
        module = importlib.util.module_from_spec(loader)
        loader.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'app').mkdir()
            (root / 'app' / 'models.json').write_text(SHIPPED.read_text(encoding='utf-8'))
            config = root / 'data' / 'standard' / 'config'
            config.mkdir(parents=True)
            old = json.loads(SHIPPED.read_text(encoding='utf-8'))
            for entry in old['models']:
                if entry.get('optional'):
                    entry['optional'] = False
            (config / 'models.json').write_text(json.dumps(old))
            module.prepare(root)
            module.prepare(root)
            models = json.loads((config / 'models.json').read_text())['models']
        ids = [m['id'] for m in models]
        self.assertEqual(len(ids), len(set(ids)))
        by_id = {m['id']: m for m in models}
        for identifier in ('whisper-kb-swedish', 'whisper-nb-norwegian', 'parakeet-english-v2', 'whisper-french', 'ctc-spanish-mx', 'sensevoice-chinese'):
            self.assertTrue(by_id[identifier].get('optional'), identifier)
        self.assertFalse(by_id['voxlingua107-lid'].get('optional'))
        self.assertFalse(by_id['whisper-large-v3'].get('optional'))


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        config = Path(self.folder.name)
        for name, value in (("CONFIG", config), ("DATABASE", config / "subsynq.db")):
            patcher = mock.patch.object(server, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        server.initialize()
        self.config = config
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def post(self, **fields):
        body = urllib.parse.urlencode({"token": server.SCAN_TOKEN, **fields}).encode()
        request = urllib.request.Request(f"http://127.0.0.1:{self.httpd.server_port}/models/pack", body)
        try:
            urllib.request.build_opener(NoRedirect).open(request, timeout=10)
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("Location") or error.read().decode()
        raise AssertionError("expected a redirect or an error")

    def test_switching_spanish_switches_both_spanish_models(self):
        self.assertEqual(self.post(language="es", enabled="1"), (303, "/settings/models?requested=pack"))
        self.assertEqual(enabled_packs(self.config), {"whisper-spanish", "ctc-spanish-mx"})
        self.assertEqual(self.post(language="es", enabled="0")[0], 303)
        self.assertEqual(enabled_packs(self.config), set())

    def test_an_unknown_language_is_refused(self):
        for language in ("pt", "", "../../etc", "alla"):
            self.assertEqual(self.post(language=language, enabled="1"), (400, "Okänt språkpaket."), language)
        self.assertEqual(enabled_packs(self.config), set())

    def test_a_single_model_can_still_be_switched_by_its_id(self):
        self.assertEqual(self.post(id="whisper-kb-swedish", enabled="1")[0], 303)
        self.assertEqual(enabled_packs(self.config), {"whisper-kb-swedish"})


if __name__ == "__main__":
    unittest.main()
