import ctypes
import os


def limit_cpu():
    if os.name != 'nt':
        return dict(priority='default', affinity=None)
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    handle = kernel.GetCurrentProcess()
    kernel.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    kernel.GetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    allowed, system = ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle, ctypes.byref(allowed), ctypes.byref(system)):
        raise OSError('Cannot read CPU affinity')
    selected = [1 << n for n in range(64) if allowed.value & (1 << n)][-2:]
    if not kernel.SetPriorityClass(handle, 0x4000) or not kernel.SetProcessAffinityMask(handle, sum(selected)):
        raise OSError('Cannot apply low-impact CPU limits')
    return dict(priority='below-normal', affinity_mask=sum(selected), logical_cpus=len(selected))
