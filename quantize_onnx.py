import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input")
    parser.add_argument("output")
    args = parser.parse_args()

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
    except ImportError as exc:
        raise SystemExit("onnxruntime is required") from exc

    quantize_dynamic(
        args.input,
        args.output,
        weight_type=QuantType.QInt8,
    )
    print(args.output)


if __name__ == "__main__":
    main()
