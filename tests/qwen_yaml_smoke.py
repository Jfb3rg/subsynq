"""Offline smoke test for the complete Qwen service image."""
import io
import _ruamel_yaml
from ruamel.yaml import YAML
from hyperpyyaml import load_hyperpyyaml
import speechbrain.inference.classifiers
import qwen_asr

safe = YAML(typ='safe')
assert safe.Parser is _ruamel_yaml.CParser
out = io.StringIO()
sample = dict(locale='sv', text='Räksmörgås', channels=[1, 2])
safe.dump(sample, out)
assert safe.load(out.getvalue()) == sample
assert load_hyperpyyaml("name: svenska\ncopy: !ref <name>\n")['copy'] == 'svenska'
print('OK CParser, YAML, HyperPyYAML, SpeechBrain, Qwen ASR')
