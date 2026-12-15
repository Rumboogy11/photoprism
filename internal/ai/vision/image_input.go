package vision

import (
	"bytes"
	"errors"
	"image/jpeg"
	"os"
	"strings"

	"github.com/gabriel-vasile/mimetype"

	"github.com/photoprism/photoprism/pkg/http/scheme"
	"github.com/photoprism/photoprism/pkg/media"
)

// ErrNotAnImage is returned when a resolved image reference does not contain image data.
var ErrNotAnImage = errors.New("reference does not contain an image")

// remoteImageData fetches and validates a remote image reference and returns its bytes.
//
// The reference MUST be an https or data URL: media.ReadUrlImage rejects local file paths,
// file: URLs, plain http, and private/loopback targets, so a caller-supplied reference can
// never read a local file. Non-image payloads are rejected as well.
func remoteImageData(ref string) ([]byte, error) {
	data, err := media.ReadUrlImage(ref, scheme.HttpsData)

	if err != nil {
		return nil, err
	}

	if mime := mimetype.Detect(data); mime == nil || !strings.HasPrefix(mime.String(), "image/") {
		return nil, ErrNotAnImage
	}

	return data, nil
}

// remoteImageDataUrl resolves a remote image reference to an inline data URL.
func remoteImageDataUrl(ref string) (string, error) {
	data, err := remoteImageData(ref)

	if err != nil {
		return "", err
	}

	return media.DataUrl(bytes.NewReader(data)), nil
}

// remoteImageBase64 resolves a remote image reference to raw base64-encoded image data.
func remoteImageBase64(ref string) (string, error) {
	data, err := remoteImageData(ref)

	if err != nil {
		return "", err
	}

	return media.DataBase64(bytes.NewReader(data)), nil
}

// localImageData reads a local image file and normalizes progressive JPEGs to baseline JPEGs.
func localImageData(fileName string) ([]byte, error) {
	data, err := os.ReadFile(fileName) // #nosec G304 fileName is a validated thumbnail path
	if err != nil {
		return nil, err
	}

	return normalizeBaselineJPEG(data), nil
}

// isProgressiveJPEG reports whether data starts with a JPEG SOI marker and contains an SOF2 (0xFFC2) frame header.
func isProgressiveJPEG(data []byte) bool {
	if len(data) < 4 || data[0] != 0xFF || data[1] != 0xD8 {
		return false
	}

	for i := 2; i < len(data)-1; {
		if data[i] != 0xFF {
			i++
			continue
		}
		marker := data[i+1]
		if marker == 0xC2 {
			return true
		}
		if marker == 0xDA || marker == 0xD9 || marker == 0xC0 {
			return false
		}
		if marker == 0xFF || marker == 0x00 || (marker >= 0xD0 && marker <= 0xD7) {
			i++
			continue
		}
		if i+3 >= len(data) {
			return false
		}
		segLen := int(data[i+2])<<8 | int(data[i+3])
		if segLen < 2 {
			return false
		}
		i += 2 + segLen
	}

	return false
}

// normalizeBaselineJPEG decodes progressive JPEGs and re-encodes them as baseline JPEGs
// so decoders such as stb_image can read them without an external fallback decoder.
// Non-progressive JPEGs and other image formats are returned unchanged.
func normalizeBaselineJPEG(data []byte) []byte {
	if !isProgressiveJPEG(data) {
		return data
	}

	img, err := jpeg.Decode(bytes.NewReader(data))
	if err != nil {
		return data
	}

	var out bytes.Buffer
	if err := jpeg.Encode(&out, img, &jpeg.Options{Quality: 90}); err != nil {
		return data
	}

	return out.Bytes()
}
