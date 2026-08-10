import logging
import os
import shutil
from config import APP_VERSION, TMP_DIR
from modules import Chronometer, execution_args
from process_input import process_input
from generate_output import generate_output

# Set up logging
logging.basicConfig(level=logging.INFO)


def run():
    """Run subtitle generation and return a process-compatible exit code."""
    chrono = Chronometer()
    chrono.start()
    exit_code = 0

    try:
        # Parse execution arguments
        args = execution_args()

        # Run the program or print the version
        if not args.version:
            transcription_run = process_input(args)
            generate_output(args, transcription_run)
        else:
            logging.info(f"Version {APP_VERSION}")
    except Exception as e:
        logging.error(f"An error occurred while running process: {str(e)}", exc_info=True)
        exit_code = 1
    finally:
        # Clean up the temporary directory
        if os.path.exists(TMP_DIR):
            shutil.rmtree(TMP_DIR)

        logging.info("Cleanup complete.")

        # Stop the chronometer and print the duration
        chrono.stop()
        chrono.print_duration()

    return exit_code


if __name__ == "__main__":
    exit_code = run()
    if exit_code:
        raise SystemExit(exit_code)

# TODO: clean input audio file
# TODO: implement unit tests
# TODO: record demo video and put it in README.md (youtube link?)
# TODO: translate generated srt to other languages
