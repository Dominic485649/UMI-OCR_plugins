"""让新建的版面子进程随拥有它的文档 worker 退出；不接管其它进程。"""
from __future__ import annotations

import ctypes as c
from ctypes import wintypes as w


class Limit(c.Structure):
    _fields_ = [('processTime', c.c_int64), ('jobTime', c.c_int64), ('flags', w.DWORD),
                ('minWorkingSet', c.c_size_t), ('maxWorkingSet', c.c_size_t), ('activeProcesses', w.DWORD),
                ('affinity', c.c_size_t), ('priority', w.DWORD), ('scheduling', w.DWORD)]


class ExtendedLimit(c.Structure):
    _fields_ = [('basic', Limit), ('ioCounters', c.c_uint64 * 6), ('memory', c.c_size_t * 4)]


def attach(pid):
    kernel = c.WinDLL('kernel32', use_last_error=True)

    def bind(name, result, args):
        fn = getattr(kernel, name)
        fn.argtypes, fn.restype = args, result
        return fn

    create = bind('CreateJobObjectW', w.HANDLE, [w.LPVOID, w.LPCWSTR])
    configure = bind('SetInformationJobObject', w.BOOL, [w.HANDLE, c.c_int, w.LPVOID, w.DWORD])
    open_process = bind('OpenProcess', w.HANDLE, [w.DWORD, w.BOOL, w.DWORD])
    assign = bind('AssignProcessToJobObject', w.BOOL, [w.HANDLE, w.HANDLE])
    close = bind('CloseHandle', w.BOOL, [w.HANDLE])
    job = create(None, None)
    if not job:
        raise c.WinError(c.get_last_error())
    try:
        info = ExtendedLimit()
        info.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not configure(job, 9, c.byref(info), c.sizeof(info)):
            raise c.WinError(c.get_last_error())
        child = open_process(0x0101, False, pid)  # PROCESS_SET_QUOTA | PROCESS_TERMINATE
        if not child:
            raise c.WinError(c.get_last_error())
        try:
            if not assign(job, child):
                raise c.WinError(c.get_last_error())
        finally:
            close(child)
    except BaseException:
        close(job)
        raise
    return lambda: close(job)
