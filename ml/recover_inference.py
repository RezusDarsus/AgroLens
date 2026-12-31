"""Recover ONLY a folded inference graph from the archived MobileNetV2 float export.

This is not the original checkpoint. The training state, augmentation and separate
batch-normalization statistics cannot be recovered. Verify the conversion on real
inputs before using this graph to test fresh quantization.
"""

import numpy as np
import tensorflow as tf
from quality import BASE, ROOT, RUNS, Predictor, image


def recover():
    source = Predictor(BASE / "nut_quality_model_float32.tflite")
    net = source.net
    tensor = {d["index"]: d for d in net.get_tensor_details()}
    L = tf.keras.layers
    inp = tf.keras.Input((224, 224, 3))
    cache = {0: inp}
    for op in net._get_ops_details():
        kind = op["op_name"]
        if kind == "DELEGATE":
            continue
        a, *rest = op["inputs"]
        out = op["outputs"][0]
        x = cache[a]
        if kind == "MUL":
            x = L.Rescaling(float(net.get_tensor(rest[0]).item()))(x)
        elif kind == "SUB":
            x = L.Rescaling(1.0, offset=-float(net.get_tensor(rest[0]).item()))(x)
        elif kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            w, b = [net.get_tensor(i) for i in rest]
            stride = int(tensor[a]["shape"][1] // tensor[out]["shape"][1])
            kwargs = dict(
                kernel_size=w.shape[1:3],
                strides=stride,
                padding="same",
                trainable=False,
            )
            if kind == "CONV_2D":
                layer = L.Conv2D(w.shape[0], **kwargs)
            else:
                layer = L.DepthwiseConv2D(**kwargs)
            x = layer(x)
            layer.set_weights([w.transpose(1, 2, 3, 0), b])
            if "project" not in tensor[out]["name"]:
                x = L.ReLU(max_value=6, name="last_conv" if out == 173 else None)(x)
        elif kind == "ADD":
            x = L.Add()([x, cache[rest[0]]])
        elif kind == "MEAN":
            x = L.GlobalAveragePooling2D()(x)
        elif kind == "FULLY_CONNECTED":
            w, b = [net.get_tensor(i) for i in rest]
            layer = L.Dense(3, name="logits", trainable=False)
            x = layer(x)
            layer.set_weights([w.T, b])
        elif kind == "SOFTMAX":
            x = L.Softmax()(x)
        else:
            raise ValueError(kind)
        cache[out] = x
    model = tf.keras.Model(
        inp, cache[net.get_output_details()[0]["index"]], name="folded_inference"
    )
    for path in (ROOT / "mobile/assets/demo_images").glob("*.jpg"):
        x = image(path)
        y = source(x)
        z = model(x[None], training=False).numpy()[0]
        print(path.name, y, z)
        np.testing.assert_allclose(y, z, atol=1e-4)
    return model


if __name__ == "__main__":
    target = RUNS / "folded.keras"
    target.parent.mkdir(exist_ok=True, parents=True)
    recover().save(target)
