# etsam-demo

Tap a point on the photo, get a mask. MobileSAM running on the phone through ExecuTorch.

The encoder runs once for the image; every tap after that runs only the decoder. That split is what
makes it interactive — on a Pixel 8a the encoder is 1.2 s and a tap is about 110 ms.

## Measured on a Pixel 8a

| | |
| --- | --- |
| encoder (once, fp32) | 1205 ms |
| decoder (per tap, fp16) | 98–133 ms |

Six taps across the frame, from a bollard to a whole building: predicted IoU 0.83–1.00, masks
covering 0% to 29% of the frame.

## Coordinates are the whole problem

SAM encodes into a 1024 square: longest side scaled, then padded from the **top left**. So three
spaces are in play — the displayed view, the source bitmap, and the padded square — and a mask
comes back at 256×256 in the third one.

A tap therefore travels: view → bitmap (undo the `FIT_CENTER` letterbox) → padded square
(`CoordinateMapper.toModelPoint`). The mask travels the other way through the same mapper. Building
both directions from one mapper is what stops a tap and its mask disagreeing about where they are.

Post-processing is [executorch-vision](https://github.com/john-rocky/executorch-vision);
preprocessing is ExecuTorch's `ImageProcessor`
([#21830](https://github.com/pytorch/executorch/pull/21830) adds the Android bindings).

## An output tensor does not outlive its Module

The natural way to write this is to encode, keep the embedding, and destroy the encoder to get its
27 MB back. That segfaults on the next decoder call with `SIGSEGV` and no Java exception to catch:
the output tensor's storage belongs to the Module that produced it.

Copy it first:

```kotlin
val embed = outputs[0].toTensor()
embedding = EValue.from(Tensor.fromBlob(embed.dataAsFloatArray, embed.shape()))
encoder.destroy()
```

## Running it

```bash
./gradlew :app:assembleDebug
adb install -r app/build/outputs/apk/debug/app-debug.apk
F=/sdcard/Android/data/io.github.johnrocky.etsamdemo/files
adb push mobilesam_encoder_xnnpack_fp32.pte $F/sam_encoder.pte
adb push mobilesam_decoder_xnnpack_fp16.pte $F/sam_decoder.pte
```

The decoder takes one foreground point. SAM also accepts background points and boxes — the tensor
shapes are `points [1,N,2]` and `labels [1,N]` with 1 = foreground, 0 = background, -1 = padding.

`app/libs/` needs `executorch_android-debug.aar` built from ExecuTorch main.

## License

BSD-3-Clause.
