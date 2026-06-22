from pathlib import Path
import json

from src.pipeline.run_pipeline import run_pipeline


def main():
    input_path = Path("examples/sample_inputs.txt")
    output_dir = Path("examples/outputs")
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Sample input file not found: {input_path}")

    lines = input_path.read_text(encoding="utf-8").splitlines()
    samples = [line.strip() for line in lines if line.strip()]

    for idx, text in enumerate(samples, start=1):
        output = run_pipeline(text)

        output_path = output_dir / f"sample_{idx:02d}.json"
        output_path.write_text(
            json.dumps(output, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        print(f"[{idx}/{len(samples)}] Saved: {output_path}")


if __name__ == "__main__":
    main()