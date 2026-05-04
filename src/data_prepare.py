import argparse

from dataloader import Human36mLoader


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare Human3.6M training data into train/val/test npz files."
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Input consolidated Human3.6M npz file or directory containing it.",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Destination directory for prepared split files.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    loader = Human36mLoader()
    summary = loader.load(src_dir=args.input, dst_dir=args.output)

    print("Data preparation completed.")
    print(f"Input:  {summary['input_file']}")
    print(f"Output: {summary['output_dir']}")
    print(f"Total sequences: {summary['num_total_sequences']}")
    for split_name, split_info in summary["splits"].items():
        print(
            f"- {split_name}: {split_info['num_sequences']} sequences "
            f"(subjects={split_info['subjects']})"
        )


if __name__ == "__main__":
    main()
