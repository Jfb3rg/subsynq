import math
import sys

_EXACT_INT = 2 ** 53


class TimeValueError(ValueError):
    pass


def _numpy_scalar(value):
    numpy = sys.modules.get('numpy')
    generic = getattr(numpy, 'generic', None) if numpy is not None else None
    if not isinstance(generic, type) or not isinstance(value, generic):
        return None
    dtype = getattr(value, 'dtype', None)
    kind, size = getattr(dtype, 'kind', None), getattr(dtype, 'itemsize', None)
    if kind == 'f' and size in (2, 4, 8):
        return float(value)  # float16/32/64 are exact in a Python float.
    if kind in ('i', 'u') and size in (1, 2, 4, 8):
        return _whole(int(value))
    raise TimeValueError('Tiden har en NumPy-typ som inte stöds.')


def _whole(number):
    if abs(number) > _EXACT_INT:
        raise TimeValueError('Tiden kan inte uttryckas exakt som flyttal.')
    return float(number)


def seconds(value, *, missing=False):
    if value is None:
        if missing:
            return None
        raise TimeValueError('Tid saknas.')
    kind = type(value)
    if kind is float:
        result = value
    elif kind is int:
        result = _whole(value)
    else:
        result = _numpy_scalar(value)
        if result is None:
            raise TimeValueError('Tiden har en typ som inte stöds.')
    if not math.isfinite(result):
        raise TimeValueError('Tiden är inte ändlig.')
    return result


def measured(item, *, optional=False):
    data = dict(item)
    for key in ('start', 'end'):
        if key in data:
            data[key] = seconds(data[key], missing=optional)
    return data


def category(value):
    if value is None:
        return 'missing'
    kind = type(value)
    if kind in (bool, int, float, str):
        return kind.__name__
    numpy = sys.modules.get('numpy')
    if numpy is not None and isinstance(value, getattr(numpy, 'generic', ())):
        return 'numpy.' + str(getattr(value, 'dtype', '?'))
    return 'other'
