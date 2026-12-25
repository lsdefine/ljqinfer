#include <cerrno>
#include <ctime>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {
// One writer per cache line. Equality is sufficient even across wrap:
// the publisher can never get more than one command ahead of a reader.
struct alignas(64) Ticket {
    uint32_t value;

    int wait(uint32_t target, int seconds) const {
        for (int i = 0; i < 50000; ++i) {
            if (__atomic_load_n(&value, __ATOMIC_ACQUIRE) == target) return 0;
            __builtin_ia32_pause();
        }
        const timespec timeout{seconds, 0};
        for (;;) {
            auto seen = __atomic_load_n(&value, __ATOMIC_ACQUIRE);
            if (seen == target) return 0;
            if (seen != target - 1) return EPROTO;
            if (syscall(SYS_futex, &value, FUTEX_WAIT, seen, &timeout) < 0
                && errno != EAGAIN && errno != EINTR) return errno;
        }
    }

    void publish(uint32_t ticket, int readers) {
        __atomic_store_n(&value, ticket, __ATOMIC_RELEASE);
        syscall(SYS_futex, &value, FUTEX_WAKE, readers);
    }
};

struct Channel {
    Ticket published, consumed[15];
    unsigned char header[1024];
};
static_assert(sizeof(Channel) <= 4096);
}  // namespace

extern "C" int command_header(Channel* channel, int rank, uint32_t ticket,
                              void* header, size_t bytes) {
    if (rank < 0 || rank >= 16 || !bytes || bytes > sizeof(channel->header)) return EINVAL;
    if (rank == 0) {
        for (auto& reader : channel->consumed)
            if (int error = reader.wait(ticket - 1, 60)) return error;
        memcpy(channel->header, header, bytes);
        channel->published.publish(ticket, 15);
    } else {
        if (int error = channel->published.wait(ticket, 5)) return error;
        memcpy(header, channel->header, bytes);
        channel->consumed[rank - 1].publish(ticket, 1);
    }
    return 0;
}

extern "C" int gather(const uint64_t* ids,int n,const char*w,const char*s,size_t rows,int width,char*out,size_t cap){if(n<1||cap<size_t(n)*288||(width!=1&&width!=4))return -1;for(int i=0;i<n;i++)if(ids[i]>=rows)return -2;for(int i=0;i<n;i++){auto k=ids[i];memcpy(out+256*i,w+256*k,256);auto d=out+256*n+32*i;if(width==4)memcpy(d,s+32*k,32);else for(int j=0;j<8;j++){unsigned v=(unsigned char)s[8*k+j];uint32_t u=v==255?0x7fc00000:v?v<<23:0x00400000;memcpy(d+4*j,&u,4);}}return n;}
