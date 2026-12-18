"""Explorer les codes latents MNIST ou CIFAR-10 directement en 2D ou par PCA."""

import argparse
from contextlib import chdir
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TRAINING_HINT = (
    "Pour enregistrer un autoencodeur de test, lancez depuis la racine du projet "
    "la commande suivante.\n"
    r".\build\python\Release\networkmanager_app.exe mnist 160 1"
)
sys.path.insert(0, str(ROOT / "build/python/Release"))
sys.path.append(str(ROOT / "build/visualisation-deps"))

try:
    from AutoEncoder import AutoEncoder
except ImportError as exc:
    raise SystemExit(f"Module AutoEncoder indisponible. Voir bindings/README.md.\n{exc}") from exc

try:
    import matplotlib.pyplot as plt
    import numpy as np
except ImportError as exc:
    raise SystemExit("Installer les dépendances avec python -m pip install matplotlib numpy") from exc


def as_image(pixels):
    values = np.clip(np.asarray(pixels), 0.0, 1.0)
    if values.size == 784:
        return values.reshape(28, 28)
    if values.size == 3072:
        # Le chargeur CIFAR-10 range les trois plans de couleur séparément.
        return values.reshape(3, 32, 32).transpose(1, 2, 0)
    raise ValueError(f"Format d'image inconnu ({values.size} valeurs).")


def test_image(size, index):
    if size == 784:
        path = ROOT / "data/mnist/t10k-images.idx3-ubyte"
        offset = 16 + index * size
    elif size == 3072:
        path = ROOT / "data/cifar10/test_batch.bin"
        offset = index * (size + 1) + 1  # ignorer l'étiquette
    else:
        raise ValueError(f"Sortie de taille {size} incompatible avec MNIST et CIFAR-10.")
    if index < 0 or index >= 10000:
        raise ValueError("L'indice de l'image doit être compris entre 0 et 9999.")
    if not path.is_file():
        print(f"{path.name} absent. Utilisation d'une entrée nulle.", file=sys.stderr)
        return np.zeros(size)
    with path.open("rb") as stream:
        stream.seek(offset)
        pixels = stream.read(size)
    if len(pixels) != size:
        raise ValueError(f"Image {index} absente ou incomplète dans {path.name}.")
    return np.frombuffer(pixels, dtype=np.uint8) / 255.0


def load_samples(size, count):
    """Lire les images et les étiquettes ensemble, dans l'ordre du jeu de test."""
    if size == 784:
        directory = ROOT / "data/mnist"
        pixels = np.fromfile(directory / "t10k-images.idx3-ubyte", dtype=np.uint8,
                             count=count * size, offset=16)
        labels = np.fromfile(directory / "t10k-labels.idx1-ubyte", dtype=np.uint8,
                             count=count, offset=8)
        classes = [str(i) for i in range(10)]
    elif size == 3072:
        directory = ROOT / "data/cifar10"
        records = np.fromfile(directory / "test_batch.bin", dtype=np.uint8,
                              count=count * (size + 1))
        if records.size != count * (size + 1):
            raise ValueError("Fichier de test CIFAR-10 incomplet.")
        records = records.reshape(count, size + 1)
        labels, pixels = records[:, 0], records[:, 1:]
        classes = ["Avion", "Auto", "Oiseau", "Chat", "Cerf", "Chien", "Grenouille",
                   "Cheval", "Bateau", "Camion"]
    else:
        raise ValueError(f"Sortie de taille {size} incompatible avec MNIST et CIFAR-10.")
    if pixels.size != count * size or labels.size != count or np.any(labels >= len(classes)):
        raise ValueError("Images ou étiquettes de test incomplètes ou invalides.")
    return pixels.reshape(count, size), labels, classes


def project_pca(codes):
    """PCA centrée, sans normalisation individuelle des coordonnées latentes."""
    if codes.ndim != 2 or min(codes.shape) < 2 or not np.isfinite(codes).all():
        raise ValueError("La PCA nécessite des codes finis d'au moins deux dimensions.")
    mean = codes.mean(axis=0)
    centered = codes - mean
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered)
    if eigenvalues[-2] <= np.finfo(float).eps * max(codes.shape) * eigenvalues[-1]:
        raise ValueError("Les codes latents ne varient pas dans deux directions indépendantes.")
    basis = vectors[:, -2:][:, ::-1]
    variance = eigenvalues[-2:][::-1] / eigenvalues.sum()
    return mean, basis, centered @ basis, variance


def connect_plane(fig, plane, update):
    def on_click(event):
        if event.inaxes is not plane or event.button != 1 or plane.get_navigate_mode():
            return
        if event.xdata is None or event.ydata is None:
            return
        update(event.xdata, event.ydata)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)


def scatter_figure(model, name, size, sample, samples, direct_axes=None):
    if not 3 <= samples <= 10000:
        raise ValueError("--samples doit être compris entre 3 et 10000.")
    if not 0 <= sample < 10000:
        raise ValueError("--sample doit être compris entre 0 et 9999.")
    pixels, labels, classes = load_samples(size, samples)
    print(f"Encodage de {samples} images…", flush=True)
    first = model.encode((pixels[0] / 255.0).tolist())
    codes = np.empty((samples, len(first)), dtype=np.float64)
    codes[0] = first
    for index, image in enumerate(pixels[1:], start=1):
        codes[index] = model.encode((image / 255.0).tolist())
    initial_code = (codes[sample] if sample < samples else
                    np.asarray(model.encode(test_image(size, sample).tolist())))
    if direct_axes is not None:
        i, j = direct_axes
        if (i, j) not in ((0, 1), (1, 0)):
            raise ValueError("Pour un code 2D, choisir --axes 0 1 ou --axes 1 0.")
        points = codes[:, [i, j]]
        initial = initial_code[[i, j]]
        description = "Espace latent 2D"
        xlabel, ylabel = f"z[{i}]", f"z[{j}]"
    else:
        mean, basis, points, variance = project_pca(codes)
        initial = (initial_code - mean) @ basis
        description = f"{codes.shape[1]} dimensions   ·   {variance.sum():.1%} de variance expliquée"
        xlabel, ylabel = (f"Composante {k} ({v:.1%})" for k, v in enumerate(variance, 1))

    fig, (plane, inverse, neighbor) = plt.subplots(
        1, 3, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    fig.subplots_adjust(left=0.065, right=0.98, top=0.79, bottom=0.23, wspace=0.23)
    fig.suptitle(f"{name}   ·   {samples} images   ·   {description}",
                 fontsize=14, weight="bold", y=0.96)
    plane.set_title("Cliquer dans le nuage de points", pad=12)
    plane.set(xlabel=xlabel, ylabel=ylabel)
    plane.set_axisbelow(True)
    plane.grid(color="#e2e8f0")
    if direct_axes is not None:
        extent = max(1.0, np.abs(points).max(), np.abs(initial).max())
        plane.set(xlim=(-extent, extent), ylim=(-extent, extent), aspect="equal")
    else:
        plane.set_aspect("equal", adjustable="datalim")
    for label, title in enumerate(classes):
        group = points[labels == label]
        if len(group):
            plane.scatter(*group.T, color=plt.cm.tab10(label), label=title, alpha=0.72,
                          s=18 if samples <= 2000 else 8, linewidths=0)
    fig.legend(loc="lower center", ncol=10, frameon=False, columnspacing=1.1,
               handletextpad=0.25, bbox_to_anchor=(0.5, 0.018))
    ring, = plane.plot([], [], "o", mfc="none", mec="black", ms=11, mew=1.6)
    marker, = plane.plot([initial[0]], [initial[1]], "+", color="black", ms=15, mew=2)
    plane.margins(0.08)

    style = dict(cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    inverse.set_axis_off()
    neighbor.set_axis_off()
    inverse.set_title("Décodage du clic" if direct_axes is not None else "PCA inverse", pad=12)
    neighbor.set_title("Voisin · image originale" if direct_axes is not None
                       else "Voisin · reconstruction", pad=12)
    empty = as_image(np.zeros(size))
    decoded = inverse.imshow(empty, **style)
    nearest = neighbor.imshow(empty, **style)
    coords = inverse.text(0.5, -0.09, "", transform=inverse.transAxes, ha="center")
    info = neighbor.text(0.5, -0.09, "", transform=neighbor.transAxes, ha="center")

    def update(x, y):
        position = np.array([x, y])
        index = np.argmin(np.sum((points - position) ** 2, axis=1))
        if direct_axes is not None:
            # Le voisin est l'image de test associée au code le plus proche.
            decoded.set_data(as_image(model.decode(position[[i, j]].tolist())))
            nearest.set_data(as_image(pixels[index] / 255.0))
        else:
            decoded.set_data(as_image(model.decode((mean + basis @ position).tolist())))
            nearest.set_data(as_image(model.decode(codes[index].tolist())))
        marker.set_data([x], [y])
        ring.set_data([points[index, 0]], [points[index, 1]])
        coords.set_text(f"Position ({x:+.2f}, {y:+.2f})")
        info.set_text(f"Image n° {index}  ·  Classe {classes[labels[index]]}")

    update(*initial)
    connect_plane(fig, plane, update)
    return fig


def manual_figure(model, name, size, sample, axes):
    image = test_image(size, sample)
    latent = model.encode(image.tolist())
    i, j = axes
    if i == j or not (0 <= i < len(latent) and 0 <= j < len(latent)):
        raise ValueError(f"Choisir deux indices distincts entre 0 et {len(latent) - 1} avec --axes.")

    fig, (plane, source, output) = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
    fig.suptitle(f"{name}  ·  {len(latent)} dimensions latentes")
    plane.set(xlim=(-1, 1), ylim=(-1, 1), xlabel=f"z[{i}]", ylabel=f"z[{j}]",
              title="Cliquer pour modifier le code latent", aspect="equal")
    plane.grid(alpha=0.25)
    plane.plot(latent[i], latent[j], "o", color="tab:blue", label="Origine")
    marker, = plane.plot([latent[i]], [latent[j]], "+", color="tab:red", ms=13, mew=2)
    plane.legend(loc="upper right")
    style = dict(cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    source.imshow(as_image(image), **style)
    source.set_title(f"Image de test n° {sample}")
    preview = output.imshow(as_image(model.decode()), **style)
    output.set_title("Reconstruction")
    source.set_axis_off()
    output.set_axis_off()

    def update(x, y):
        latent[i], latent[j] = x, y
        preview.set_data(as_image(model.decode(latent)))
        marker.set_data([latent[i]], [latent[j]])

    connect_plane(fig, plane, update)
    return fig


def create_figure(model, name, sample=0, axes=None, samples=1000):
    dimensions = len(model.encode())
    size = len(model.decode())
    if dimensions == 2:
        return scatter_figure(model, name, size, sample, samples,
                              (0, 1) if axes is None else axes)
    if axes is not None:
        return manual_figure(model, name, size, sample, axes)
    return scatter_figure(model, name, size, sample, samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_id", nargs="?", type=int, help="ID du modèle enregistré")
    parser.add_argument("--sample", type=int, default=0, help="Indice de l'image de départ")
    parser.add_argument("--samples", type=int, default=1000, help="Nombre d'images du nuage (1000 par défaut)")
    parser.add_argument("--axes", nargs=2, type=int, metavar=("X", "Y"),
                        help="Mode manuel sans PCA, modifier les coordonnées latentes X et Y")
    args = parser.parse_args()

    # Le module C++ cherche data/models depuis le répertoire de travail.
    with chdir(ROOT):
        names = AutoEncoder.viewModels()
        if not names:
            raise ValueError(f"Aucun modèle dans data/models.\n{TRAINING_HINT}")
        for index, name in enumerate(names):
            print(f"[{index}] {name}")
        index = args.model_id
        if index is None:
            index = int(input("ID de l'autoencodeur > "))
        if not 0 <= index < len(names):
            raise ValueError("ID de modèle inconnu.")
        try:
            model = AutoEncoder(index)
        except ValueError as exc:
            raise ValueError(
                f"Impossible de charger {names[index]} comme autoencodeur. {exc}\n{TRAINING_HINT}"
            ) from exc

    create_figure(model, names[index], args.sample, args.axes, args.samples)
    plt.show()


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, IndexError, EOFError, np.linalg.LinAlgError) as exc:
        sys.exit(f"Erreur — {exc}")
