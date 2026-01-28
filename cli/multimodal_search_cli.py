import argparse
import sys
import os

# Ensure the library can be imported
sys.path.append(os.getcwd())
from lib.multimodal_search import verify_image_embedding, image_search_command

def main():
    parser = argparse.ArgumentParser(description="Multimodal Search CLI")
    subparsers = parser.add_subparsers(dest="command")

    # verify_image_embedding command
    verify_parser = subparsers.add_parser("verify_image_embedding")
    verify_parser.add_argument("image_path", type=str)

    # image_search command
    search_parser = subparsers.add_parser("image_search")
    search_parser.add_argument("image_path", type=str)

    args = parser.parse_args()

    if args.command == "verify_image_embedding":
        verify_image_embedding(args.image_path)
    elif args.command == "image_search":
        results = image_search_command(args.image_path)
        for i, res in enumerate(results, 1):
            # Formatted string matches the expected output: 1. Title (similarity: 0.XXX)
            print(f"{i}. {res['title']} (similarity: {res['similarity']:.3f})")
            print(f"   {res['description']}\n")

if __name__ == "__main__":
    main()
