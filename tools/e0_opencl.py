"""E0 opencl for SubSynq."""
import io
import wave

from e0_harness import synthetic_wav


def main():
    import numpy as np
    import pyopencl as cl
    devices = [d for platform in cl.get_platforms() for d in platform.get_devices(device_type=cl.device_type.GPU)]
    if not devices:
        raise SystemExit('Ingen OpenCL-GPU hittades. Provet har inte körts.')
    gpu = devices[0]
    context = cl.Context([gpu])
    queue = cl.CommandQueue(context)
    program = cl.Program(context, """
        __kernel void peak(__global const short *signal, __global int *result) {
            int frame = get_global_id(0);
            int maximum = 0;
            for (int i = 0; i < 160; ++i) {
                int value = signal[160 * frame + i];
                maximum = max(maximum, value < 0 ? -value : value);
            }
            result[frame] = maximum;
        }
    """).build()
    with wave.open(io.BytesIO(synthetic_wav(seconds=10))) as wav:
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype='<i2').copy()
    # Make the strongest sample in each frame unique, including the PCM16 signed limit.
    samples[::160] = np.arange(-32768, -31768, dtype=np.int16)
    expected = np.abs(samples.astype(np.int32).reshape(-1, 160)).max(axis=1)
    actual = np.empty_like(expected)
    src = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=samples)
    dst = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, actual.nbytes)
    program.peak(queue, actual.shape, None, src, dst)
    cl.enqueue_copy(queue, actual, dst).wait()
    np.testing.assert_array_equal(actual, expected)
    print(gpu.name, gpu.global_mem_size, len(actual), 'PCM frames OK')


if __name__ == '__main__':
    main()
