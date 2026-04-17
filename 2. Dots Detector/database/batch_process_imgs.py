import argparse
import os
from pathlib import Path

import cv2

from sheet_processor import procesar_una_imagen

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

EXTENSIONES_VALIDAS = {".jpg", ".jpeg"}


def listar_imagenes(carpeta):
    return sorted(
        f
        for f in os.listdir(carpeta)
        if os.path.isfile(os.path.join(carpeta, f))
        and Path(f).suffix.lower() in EXTENSIONES_VALIDAS
    )


def main():
    parser = argparse.ArgumentParser(
        description="Procesa imágenes JPEG de imgs_jpeg: detecta la hoja y aplica perspectiva."
    )
    parser.add_argument(
        "--input-dir",
        default=os.path.join(BASE_DIR, "imgs_jpeg"),
        help="Carpeta con imágenes de entrada (por defecto: imgs_jpeg)",
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "imgs"),
        help="Carpeta de salida (por defecto: imgs)",
    )
    parser.add_argument(
        "--altura-deteccion",
        type=int,
        default=1200,
        help="Altura máxima en píxeles para la detección (redimensiona manteniendo aspecto).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Procesar solo las N primeras imágenes (0 = todas).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Guarda vistas de depuración en output_dir/debug/",
    )
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    archivos = listar_imagenes(input_dir)
    if args.limit and args.limit > 0:
        archivos = archivos[: args.limit]

    if not archivos:
        print(f"No se encontraron imágenes .jpg o .jpeg en: {input_dir}")
        return

    debug_dir = os.path.join(output_dir, "debug")
    if args.debug:
        os.makedirs(debug_dir, exist_ok=True)

    print(f"Se encontraron {len(archivos)} imágenes para procesar.\n")

    for nombre_archivo in archivos:
        ruta_entrada = os.path.join(input_dir, nombre_archivo)
        nombre_salida = f"{Path(nombre_archivo).stem}_final.jpeg"
        ruta_salida = os.path.join(output_dir, nombre_salida)

        try:
            if args.debug:
                _, dbg_dict = procesar_una_imagen(
                    input_path=ruta_entrada,
                    output_path=ruta_salida,
                    calidad=95,
                    mejorar=False,
                    debug=True,
                    altura_deteccion=args.altura_deteccion,
                )
                metodo = dbg_dict.get("method", "?")
                dbg_path = os.path.join(
                    debug_dir, f"{Path(nombre_archivo).stem}_detected.jpg"
                )
                cv2.imwrite(dbg_path, dbg_dict["detected"])
                print(
                    f"[OK] {nombre_archivo} -> {nombre_salida}  [{metodo}]  debug: {dbg_path}"
                )
            else:
                procesar_una_imagen(
                    input_path=ruta_entrada,
                    output_path=ruta_salida,
                    calidad=95,
                    mejorar=False,
                    debug=False,
                    altura_deteccion=args.altura_deteccion,
                )
                print(f"[OK] {nombre_archivo} -> {nombre_salida}")

        except Exception as e:
            print(f"[ERROR] {nombre_archivo}: {e}")

    print("\nProceso terminado.")


if __name__ == "__main__":
    main()
