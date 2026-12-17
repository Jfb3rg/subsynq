from pathlib import Path
import re
import unittest

COMPOSE = Path(__file__).resolve().parents[1]/'compose.dev.yaml'


class EngineMemoryTests(unittest.TestCase):
    def test_the_dev1_translation_engine_has_the_prompt_cache_switched_off(self):
        if not COMPOSE.is_file():
            self.skipTest('compose.dev.yaml is not mounted in this test environment')
        text = COMPOSE.read_text(encoding='utf-8')
        block = text[text.index('  translate-engine:'):]
        block = re.split(r'\n  [a-z][a-z0-9-]*:\n', block[len('  translate-engine:'):], maxsplit=1)[0]
        self.assertRegex(block, r'LLAMA_ARG_CACHE_RAM:\s*"0"')
        self.assertIn('mem_limit: 16g', block)


if __name__ == '__main__':
    unittest.main()
