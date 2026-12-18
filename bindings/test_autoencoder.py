"""Exercise the Python module with a C++ export in an isolated model directory."""

import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


def main(module_dir, application):
    sys.path.insert(0, module_dir)
    from AutoEncoder import AutoEncoder, MSE, SGD, SgdConfig

    original = Path.cwd()
    with tempfile.TemporaryDirectory() as work:
        try:
            os.chdir(work)
            data = Path("data/mnist")
            data.mkdir(parents=True)
            pixels = bytes(range(28)) * 28
            for prefix in ("train", "t10k"):
                (data / f"{prefix}-images.idx3-ubyte").write_bytes(
                    struct.pack(">IIII", 2051, 1, 28, 28) + pixels
                )
                (data / f"{prefix}-labels.idx1-ubyte").write_bytes(struct.pack(">IIB", 2049, 1, 0))
            subprocess.run([application, "mnist", "1", "1"], check=True)
            assert AutoEncoder.viewModels() == ["mnist_autoencoder"]
            model = AutoEncoder(0, SGD(0.02), MSE(), SgdConfig(0.02))
            image = [p / 255 for p in pixels]
            latent = model.encode(image)
            assert model.latent_layer == 2 and len(latent) == 2
            before = model.predict(image)
            assert len(before) == 784 and model.decode(latent) == before
            model.setLatentSpace(latent)
            assert model.decode() == before
            model.train(image, batch_size=1, epochs=1)
            after = model.predict(image)
            assert after != before
            model.exportModel()
            assert AutoEncoder(1).predict(image) == after
            model.importModel(0)
            assert model.predict(image) == before
            for operation, error in [
                (lambda: AutoEncoder(99), IndexError),
                (lambda: AutoEncoder(0, latent_layer=5), ValueError),
                (lambda: model.encode([0]), ValueError),
                (lambda: model.decode([0]), ValueError),
                (lambda: model.train([0]), ValueError),
                (lambda: model.train(image, batch_size=0), ValueError),
            ]:
                try:
                    operation()
                except error:
                    continue
                raise AssertionError(f"Expected {error}")
        finally:
            os.chdir(original)


if __name__ == "__main__":
    main(*sys.argv[1:])
