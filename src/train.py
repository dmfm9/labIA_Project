"""Script central de treino com seletor de modelo para integração no pipeline CI/CD."""

import argparse
from pathlib import Path

from train_lightgbm import main as train_lightgbm_main
from train_xgboost import main as train_xgboost_main
from train_random_forest import main as train_random_forest_main


def main():
    parser = argparse.ArgumentParser(description="Seletor central de treino de modelos para MLOps.")
    parser.add_argument(
        "--model",
        choices=["lightgbm", "xgboost", "random_forest"],
        default="lightgbm",
        help="Seleciona qual o modelo a treinar.",
    )
    
    # Separa o argumento --model e passa o resto dos argumentos para o script correspondente
    args, unknown = parser.parse_known_args()


    print(f" A iniciar o treino para o modelo: {args.model.upper()}")
    
    if args.model == "lightgbm":
        train_lightgbm_main(unknown)
    elif args.model == "xgboost":
        train_xgboost_main(unknown)
    elif args.model == "random_forest":
        train_random_forest_main(unknown)
    else:
        raise ValueError(f"Modelo desconhecido: {args.model}")


if __name__ == "__main__":
    main()