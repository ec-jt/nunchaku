"""Linux process-shared futex barrier for ranks on one host, initialized by Gloo."""

import ctypes
import mmap
import os
import uuid

import torch.distributed as dist


class LocalBarrier:
    def __init__(self, group):
        self.group = group
        self.rank = dist.get_rank(group)
        libc = self.libc = ctypes.CDLL(None)
        for name in (
            "pthread_barrierattr_init",
            "pthread_barrierattr_destroy",
            "pthread_barrier_wait",
            "pthread_barrier_destroy",
        ):
            getattr(libc, name).argtypes = [ctypes.c_void_p]
        libc.pthread_barrierattr_setpshared.argtypes = [ctypes.c_void_p, ctypes.c_int]
        libc.pthread_barrier_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint]
        name = [f"/dev/shm/h3-barrier-{uuid.uuid4().hex}" if self.rank == 0 else None]
        dist.broadcast_object_list(name, src=0, group=group)
        flags = os.O_RDWR | (os.O_CREAT | os.O_EXCL if self.rank == 0 else 0)
        if self.rank == 0:
            fd = os.open(name[0], flags, 0o600)
            os.ftruncate(fd, mmap.PAGESIZE)
        dist.barrier(group=group)
        if self.rank != 0:
            fd = os.open(name[0], flags)
        self.memory = mmap.mmap(fd, mmap.PAGESIZE, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        os.close(fd)
        self.cell = ctypes.c_char.from_buffer(self.memory)
        self.pointer = ctypes.addressof(self.cell)
        if self.rank == 0:
            attributes = ctypes.create_string_buffer(64)
            self.check(libc.pthread_barrierattr_init(attributes))
            self.check(libc.pthread_barrierattr_setpshared(attributes, 1))
            self.check(libc.pthread_barrier_init(self.pointer, attributes, dist.get_world_size(group)))
            self.check(libc.pthread_barrierattr_destroy(attributes))
        dist.barrier(group=group)
        if self.rank == 0:
            os.unlink(name[0])

    @staticmethod
    def check(status):
        if status:
            raise OSError(status, os.strerror(status))

    def wait(self):
        status = self.libc.pthread_barrier_wait(self.pointer)
        if status not in (0, -1):
            self.check(status)

    def close(self):
        dist.barrier(group=self.group)
        if self.rank == 0:
            self.check(self.libc.pthread_barrier_destroy(self.pointer))
        dist.barrier(group=self.group)
        del self.cell
        self.memory.close()
