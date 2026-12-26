//go:build cgo && (linux || darwin)

package catboost

/*
#cgo CFLAGS: -O3 -Wall -Wextra
#cgo linux LDFLAGS: -ldl
#include <stdlib.h>
#include "bridge.h"
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"
)

// LibraryEnvVar is the environment variable checked for an explicit path
// to libcatboostmodel.so or libcatboostmodel.dylib.
const LibraryEnvVar = "CATBOOST_LIBRARY_PATH"

var (
	loaderMu       sync.Mutex
	loaderReady    atomic.Bool
	configuredPath string
	loadedPath     string
)

// ApplierHeaderVersion returns the CatBoost C API header version compiled into this package.
func ApplierHeaderVersion() string {
	return fmt.Sprintf("v%d.%d.%d", C.CATBOOST_APPLIER_MAJOR, C.CATBOOST_APPLIER_MINOR, C.CATBOOST_APPLIER_FIX)
}

// SetSharedLibraryPath sets an explicit path to libcatboostmodel before the library is loaded.
// Prefer calling [Init] directly to validate and load the library immediately.
func SetSharedLibraryPath(path string) {
	loaderMu.Lock()
	defer loaderMu.Unlock()
	if !loaderReady.Load() {
		configuredPath = path
	}
}

// LoadedLibraryPath returns the path or soname used to load libcatboostmodel,
// or an empty string if the shared library has not been loaded yet.
func LoadedLibraryPath() string {
	loaderMu.Lock()
	defer loaderMu.Unlock()
	return loadedPath
}

// SupportsZeroCopy reports whether the loaded libcatboostmodel binary exports
// LoadFullModelZeroCopy (available in CatBoost >= v1.2.9).
// If the shared library has not been loaded yet, SupportsZeroCopy attempts to initialize it
// and returns false if loading fails.
func SupportsZeroCopy() bool {
	if !loaderReady.Load() {
		if err := ensureLoaded(); err != nil {
			return false
		}
	}
	return bool(C.cb_supports_zero_copy())
}

// Init loads libcatboostmodel from the given path (or resolves it automatically if path is empty).
// Calling Init is optional; [LoadFromFile], [LoadFromBuffer], and [HashCatFeature] automatically
// initialize the library on first use.
func Init(path string) error {
	if path == "" && loaderReady.Load() {
		return nil
	}

	loaderMu.Lock()
	defer loaderMu.Unlock()

	if loaderReady.Load() {
		if path != "" && path != loadedPath && path != configuredPath {
			return fmt.Errorf("%w: loaded %q, requested %q", ErrAlreadyInitialized, loadedPath, path)
		}
		return nil
	}

	if path != "" {
		if err := tryLoadSingle(path); err != nil {
			return err
		}
		configuredPath = path
		loadedPath = path
		loaderReady.Store(true)
		return nil
	}

	return loadUnlocked()
}

func ensureLoaded() error {
	if loaderReady.Load() {
		return nil
	}
	loaderMu.Lock()
	defer loaderMu.Unlock()
	if loaderReady.Load() {
		return nil
	}
	return loadUnlocked()
}

func loadUnlocked() error {
	if runtime.GOOS != "linux" && runtime.GOOS != "darwin" {
		return ErrUnsupportedPlatform
	}

	if configuredPath != "" {
		if err := tryLoadSingle(configuredPath); err != nil {
			return err
		}
		loadedPath = configuredPath
		loaderReady.Store(true)
		return nil
	}

	if envPath := strings.TrimSpace(os.Getenv(LibraryEnvVar)); envPath != "" {
		if err := tryLoadSingle(envPath); err != nil {
			return err
		}
		loadedPath = envPath
		loaderReady.Store(true)
		return nil
	}

	candidates := defaultLibraryCandidates()
	var lastErr string
	for _, candidate := range candidates {
		msg, ok := dlopenCandidate(candidate)
		if ok {
			loadedPath = candidate
			loaderReady.Store(true)
			return nil
		}
		lastErr = msg
	}

	return fmt.Errorf("%w (tried %s; set %s or call Init): %s",
		ErrLibraryNotFound, strings.Join(candidates, ", "), LibraryEnvVar, lastErr)
}

func tryLoadSingle(path string) error {
	msg, ok := dlopenCandidate(path)
	if !ok {
		return fmt.Errorf("%w %q: %s", ErrLibraryLoad, path, msg)
	}
	return nil
}

func dlopenCandidate(path string) (string, bool) {
	cPath := C.CString(path)
	defer C.free(unsafe.Pointer(cPath))

	var errBuf [cErrBufSize]C.char
	if !C.cb_load_library(cPath, &errBuf[0], C.size_t(len(errBuf))) {
		return C.GoString(&errBuf[0]), false
	}
	return "", true
}

func defaultLibraryCandidates() []string {
	if runtime.GOOS == "darwin" {
		return []string{
			"libcatboostmodel.dylib",
			"/usr/local/lib/libcatboostmodel.dylib",
			"/opt/homebrew/lib/libcatboostmodel.dylib",
		}
	}
	return []string{
		"libcatboostmodel.so",
		"/usr/local/lib/libcatboostmodel.so",
		"/usr/lib/libcatboostmodel.so",
	}
}
