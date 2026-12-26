#pragma once

// A thread_local object with a destructor that also works with MinGW.
//
//     static thread_local core_tls::object<std::vector<float>> tls;
//     std::vector<float>& scratch = *tls;
//
// MinGW frees the thread_local storage of a thread before it runs the destructors of
// the objects in it. On every thread but the main one, a thread_local std::vector then
// frees whatever pointer it finds in freed memory: heap corruption (0xC0000374), now and
// then, when a thread ends. So there the object lives on the heap, thread_local storage
// only holds the pointer, and Windows itself deletes the object when the thread ends.
// Elsewhere this is a plain thread_local object.

#include <utility>

#if defined(__MINGW32__)
#include <new>

// As in <windows.h>, whose macros a header used everywhere should not bring along.
extern "C" {
__declspec(dllimport) unsigned long __stdcall FlsAlloc(void(__stdcall*)(void*));
__declspec(dllimport) void* __stdcall FlsGetValue(unsigned long);
__declspec(dllimport) int __stdcall FlsSetValue(unsigned long, void*);
}
#endif

namespace core_tls {

#if defined(__MINGW32__)

struct owned {
    owned* next;
    void* ptr;
    void (*destroy)(void*);
};

inline void __stdcall destroy_all(void* list) {
    for (owned* o = static_cast<owned*>(list); o;) {
        owned* next = o->next;
        o->destroy(o->ptr);
        delete o;
        o = next;
    }
}

// Deletes `ptr` when the calling thread ends.
template <typename T> T* own(T* ptr) {
    static const unsigned long slot = FlsAlloc(destroy_all);
    if (slot != 0xffffffffUL) { // else the object is never deleted
        owned* first = static_cast<owned*>(FlsGetValue(slot));
        FlsSetValue(slot, new owned{first, ptr, [](void* p) { delete static_cast<T*>(p); }});
    }
    return ptr;
}

template <typename T> class object {
public:
    T& operator*() {
        return get([] { return T(); });
    }
    // `make` creates the object on first use in each thread.
    template <typename F> T& get(F make) {
        if (!ptr_)
            ptr_ = own(new T(make()));
        return *ptr_;
    }

private:
    T* ptr_ = nullptr;
};

#else

template <typename T> class object {
public:
    T& operator*() { return value_; }
    template <typename F> T& get(F make) {
        if (!made_) {
            value_ = make();
            made_ = true;
        }
        return value_;
    }

private:
    T value_{};
    bool made_ = false;
};

#endif

} // namespace core_tls
