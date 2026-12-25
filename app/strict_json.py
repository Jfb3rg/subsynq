import json
import math


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('JSON har dubbla fält.')
    return result


def _constant(name):
    raise ValueError(f'JSON har ett otillåtet talvärde ({name}).')


def _finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('JSON har ett tal utanför giltigt område.')
    return value


def loads(text):
    if not isinstance(text, (str, bytes, bytearray)):
        raise ValueError('JSON saknar text.')
    try:
        return json.loads(text, object_pairs_hook=_unique, parse_constant=_constant, parse_float=_finite)
    except RecursionError as error:
        raise ValueError('JSON är för djupt nästlat.') from error


def fields(value, schema):
    kind = schema.get('type')
    if kind == 'object':
        allowed = schema.get('properties', {})
        if (not isinstance(value,dict) or not set(schema.get('required', ())) <= value.keys()
                or schema.get('additionalProperties') is False and value.keys()-allowed.keys()):
            raise ValueError('Ogiltiga fält i modellsvar.')
        for name in value.keys() & allowed.keys():
            fields(value[name],allowed[name])
    elif kind == 'array':
        if not isinstance(value,list) or len(value) > schema.get('maxItems',len(value)):
            raise ValueError('Ogiltig lista i modellsvar.')
        for item in value:
            fields(item,schema.get('items',{}))
    elif kind == 'string':
        if not isinstance(value,str) or len(value) > schema.get('maxLength',len(value)):
            raise ValueError('Ogiltig text i modellsvar.')
    elif kind == 'integer' and type(value) is not int or kind == 'boolean' and type(value) is not bool:
        raise ValueError('Ogiltig datatyp i modellsvar.')
