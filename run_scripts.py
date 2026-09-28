import importlib
import argparse
import sys

"""
dispatcher script
can queue multiple scripts to be run one after another sequentially.
"""

def main():
    # print("\nReceived the following arguments:\n|---->", " ".join(sys.argv))
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scripts",
        nargs="+",                   # <── allow multiple
        required=True,
        help="scripts to run"
    )
    args, unknown = parser.parse_known_args()

    for script in args.scripts:
        module_name = f"mech_interp.scripts.{script}"
        script_module = importlib.import_module(module_name)

        if not hasattr(script_module, "run"):
            raise ValueError(f"Script '{script}' must have a run(args_list) function.")

        # Each experiment receives same unknown args (or you could customize)
        script_module.run(unknown)


if __name__ == "__main__":
    main()
