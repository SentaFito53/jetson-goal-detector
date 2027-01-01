"""Small direct reader for a USB camera on 64-bit Linux (Python 3.6, no extra packages). Gives raw frames with the driver's time stamp."""
import ctypes as C, fcntl, mmap, os, select, struct

EXPOSURE_AUTO, EXPOSURE, PRIORITY, GAIN = 0x009a0901, 0x009a0902, 0x009a0903, 0x00980913
CONTROLS = dict(exposure_auto=EXPOSURE_AUTO, exposure_absolute=EXPOSURE, exposure_auto_priority=PRIORITY, gain=GAIN)


def _io(d, nr, size): return (d << 30) | (size << 16) | (ord("V") << 8) | nr


class Buf(C.Structure):
    _fields_ = [("index", C.c_uint32), ("type", C.c_uint32), ("used", C.c_uint32), ("flags", C.c_uint32), ("field", C.c_uint32), ("_p", C.c_uint32),
                ("sec", C.c_int64), ("usec", C.c_int64), ("timecode", C.c_uint8 * 16), ("sequence", C.c_uint32), ("memory", C.c_uint32),
                ("offset", C.c_uint64), ("length", C.c_uint32), ("r1", C.c_uint32), ("r2", C.c_uint32), ("_p2", C.c_uint32)]


assert C.sizeof(Buf) == 88


class Cam:
    def __init__(self, dev="/dev/video0"):
        self.fd, self.maps = os.open(dev, os.O_RDWR | os.O_NONBLOCK), []

    def name(self):
        b = bytearray(104); fcntl.ioctl(self.fd, _io(2, 0, 104), b); return bytes(b[16:48]).split(b"\0")[0].decode()

    def get(self, cid):
        b = bytearray(struct.pack("Ii", cid, 0)); fcntl.ioctl(self.fd, _io(3, 27, 8), b); return struct.unpack("Ii", b)[1]

    def set(self, cid, v): fcntl.ioctl(self.fd, _io(3, 28, 8), bytearray(struct.pack("Ii", cid, v)))

    def limits(self, cid):
        b = bytearray(68); struct.pack_into("I", b, 0, cid); fcntl.ioctl(self.fd, _io(3, 36, 68), b); return struct.unpack_from("iiii", b, 40)

    def modes(self):
        out = []
        for i in range(20):
            f = bytearray(64); struct.pack_into("II", f, 0, i, 1)
            try: fcntl.ioctl(self.fd, _io(3, 2, 64), f)
            except OSError: break
            four = bytes(f[44:48]).decode()
            for j in range(60):
                s = bytearray(44); struct.pack_into("I4s", s, 0, j, four.encode())
                try: fcntl.ioctl(self.fd, _io(3, 74, 44), s)
                except OSError: break
                w, h = struct.unpack_from("II", s, 12); v = bytearray(52); struct.pack_into("I4sII", v, 0, 0, four.encode(), w, h)
                try: fcntl.ioctl(self.fd, _io(3, 75, 52), v)
                except OSError: continue
                n, d = struct.unpack_from("II", v, 20); out.append((four, w, h, round(float(d) / n, 1)))
        return out

    def start(self, w=1280, h=720, four="MJPG", fps=30, count=4):
        f = bytearray(208); struct.pack_into("I", f, 0, 1); struct.pack_into("II4sI", f, 8, w, h, four.encode(), 1)
        fcntl.ioctl(self.fd, _io(3, 5, 208), f); got = struct.unpack_from("II4s", f, 8)
        p = bytearray(204); struct.pack_into("I", p, 0, 1); struct.pack_into("II", p, 12, 1, fps); fcntl.ioctl(self.fd, _io(3, 22, 204), p)
        r = bytearray(struct.pack("5I", count, 1, 1, 0, 0)); fcntl.ioctl(self.fd, _io(3, 8, 20), r)
        for i in range(struct.unpack_from("I", r)[0]):
            b = Buf(index=i, type=1, memory=1); fcntl.ioctl(self.fd, _io(3, 9, 88), b)
            self.maps.append(mmap.mmap(self.fd, b.length, offset=b.offset & 0xffffffff)); fcntl.ioctl(self.fd, _io(3, 15, 88), b)
        fcntl.ioctl(self.fd, _io(1, 18, 4), struct.pack("i", 1)); return got[0], got[1], got[2].decode()

    def read(self, newest=True):
        """(time stamp, frame number, raw bytes). With newest, older waiting frames are skipped."""
        if not select.select([self.fd], [], [], 3)[0]:
            raise RuntimeError("the camera gave no picture for 3 s")
        got = None
        while True:
            b = Buf(type=1, memory=1)
            try: fcntl.ioctl(self.fd, _io(3, 17, 88), b)
            except BlockingIOError: break
            if got: fcntl.ioctl(self.fd, _io(3, 15, 88), got)
            got = b
            if not newest: break
        if not got: return self.read(newest)
        out = got.sec + got.usec * 1e-6, got.sequence, self.maps[got.index][:got.used]
        fcntl.ioctl(self.fd, _io(3, 15, 88), got)        # clears the fields of got
        return out

    def close(self):
        try: fcntl.ioctl(self.fd, _io(1, 19, 4), struct.pack("i", 1))
        except OSError: pass
        for m in self.maps: m.close()
        os.close(self.fd)
