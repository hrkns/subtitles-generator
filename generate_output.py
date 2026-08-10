import logging
import datetime
import os
import tempfile
from dataclasses import dataclass

from modules import TranscriptionRun

# Set up logging
logging.basicConfig(level=logging.INFO)


@dataclass(frozen=True)
class OutputResult:
    """The immutable generated draft and the exact content published to disk."""

    resolved_path: str
    generated_content: str
    published_content: str
    merged: bool


def atomic_write_text(path, content):
    """Atomically replace ``path`` with UTF-8 text from the same directory."""

    output_directory = os.path.dirname(os.path.abspath(path))
    temporary_path = None
    try:
        descriptor, temporary_path = tempfile.mkstemp(
            prefix=f".{os.path.basename(path)}.",
            suffix=".tmp",
            dir=output_directory,
        )
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as output_file:
            output_file.write(content)
            output_file.flush()
            os.fsync(output_file.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.remove(temporary_path)


def serialize_srt_text(content):
    """Apply the platform newline translation used by the legacy writer."""

    if os.linesep == "\n":
        return content
    return content.replace("\n", os.linesep)

class Subtitle:
    def __init__(self, index, start, end, text):
        self.index = index
        self.start = start
        self.end = end
        self.text = text

    @classmethod
    def from_srt_block(cls, block):
        lines = block.strip().split("\n")
        index = lines[0]
        start, end = cls.parse_time_range(lines[1])
        text = "\n".join(lines[2:]).strip()
        return cls(index, start, end, text)

    @staticmethod
    def parse_time_range(time_range):
        time_format = '%H:%M:%S,%f'
        start_str, end_str = time_range.split(" --> ")
        start = datetime.datetime.strptime(start_str.strip(), time_format).time()
        end = datetime.datetime.strptime(end_str.strip(), time_format).time()
        return start, end

    @staticmethod
    def time_to_str(time):
        return time.strftime('%H:%M:%S,%f')[:-3]  # remove last three digits (micro -> milliseconds)

    def to_srt_block(self):
        start_str = self.time_to_str(self.start)
        end_str = self.time_to_str(self.end)
        return f"{self.index}\n{start_str} --> {end_str}\n{self.text}\n"

def validate_output(path):
    """
    Validate the provided path depending on whether it's an SRT file or a directory.

    :param path: Path to the SRT file or directory.
    :type path: str
    :return: True if the destination location exists (and warns about potential overwrite); False if output directory doesn't exist.
    :rtype: bool
    """
    if not path:
        raise ValueError("Output path must not be empty")

    # Check if path is a directory or a file
    if os.path.isdir(path):
        # The path is a directory; check if it exists
        if os.path.exists(path):
            return os.path.join(path, "output.srt")
        else:
            raise Exception(f"Output directory does not exist: {path}")
    else:
        # Expecting the path to be an SRT file from this point onwards
        if not path.lower().endswith('.srt'):
            raise ValueError("Invalid output file type. Please provide a path to an '.srt' file.")

        # Determine the output directory
        output_directory = os.path.dirname(path)

        # Check if the output directory exists
        if not os.path.exists(output_directory):
            raise Exception(f"Output directory does not exist: {path}")

        # Check if the file itself exists
        if os.path.exists(path):
            logging.warning(f"The file {path} already exists and will be overwritten.")

        return path

def convert_to_srt_time(time_in_seconds):
    formatted_time = datetime.timedelta(seconds=time_in_seconds)
    hours, remainder = divmod(formatted_time.seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    hours += formatted_time.days * 24  # add days to hours if there are any
    milliseconds = formatted_time.microseconds // 1000
    return "{:02}:{:02}:{:02},{:03}".format(hours, minutes, seconds, milliseconds)

def generate_subtitle_entry(index, start_time, end_time, text):
    """Generate a subtitle entry."""
    start_srt = convert_to_srt_time(start_time)
    end_srt = convert_to_srt_time(end_time)
    return f"{index}\n{start_srt} --> {end_srt}\n{text}\n\n"

def create_srt_content(transcription_run):
    """Create legacy-compatible SRT content from a canonical transcription run."""
    if not isinstance(transcription_run, TranscriptionRun):
        raise TypeError("SRT generation requires a canonical TranscriptionRun.")

    index = 1
    current_text = None
    start_time = None
    end_time = None
    entries = []

    for segment in transcription_run.segments:
        segment_start = segment.start_ms / 1000
        segment_end = segment.end_ms / 1000
        if current_text is not None and current_text != segment.text:
            entries.append(generate_subtitle_entry(index, start_time, end_time, current_text))
            index += 1
            current_text = segment.text
            start_time = segment_start
            end_time = segment_end
        else:
            if current_text is None:
                current_text = segment.text
                start_time = segment_start
            end_time = segment_end

    if current_text is not None:
        entries.append(generate_subtitle_entry(index, start_time, end_time, current_text))

    return ''.join(entries)

def parse_srt(srt_content):
    blocks = srt_content.split("\n\n")
    return [Subtitle.from_srt_block(block) for block in blocks if block.strip()]

def merge_srt_content(srt1_content, srt2_content):
    subtitles1 = parse_srt(srt1_content)
    subtitles2 = parse_srt(srt2_content)

    # Logic for replacing the content from srt1 with srt2 based on the time range.
    merged_subtitles = subtitles1
    for sub2 in subtitles2:
        # Remove any overlapping subtitles from srt1
        merged_subtitles = [sub for sub in merged_subtitles if not (sub.start < sub2.end and sub2.start < sub.end)]
        # Merge the subtitles list while maintaining the order
        merged_subtitles = sorted(merged_subtitles + [sub2], key=lambda sub: sub.start)
        # Re-index the subtitles
        i = 1  # subtitle index for the new merged content
        for sub in merged_subtitles:
            sub.index = i
            i += 1

    # Convert the merged subtitles back to SRT format
    merged_srt_content = "\n\n".join(sub.to_srt_block() for sub in merged_subtitles)
    return merged_srt_content

def process_directory(output_path, transcription_run, merge_subtitles=False):
    try:
        logging.info("Processing canonical transcription run")
        logical_generated_content = create_srt_content(transcription_run).strip()
        logical_published_content = logical_generated_content
        logging.info("Completed processing canonical transcription run")

        merged_existing_output = bool(merge_subtitles and os.path.exists(output_path))
        if merged_existing_output:
            # If the merge flag is set, merge the new subtitles with the existing ones.
            logging.info(f"Merging generated subtitles with existing ones")
            with open(output_path, 'r', encoding='utf-8') as file:
                existing_srt_content = file.read()
            logical_published_content = merge_srt_content(
                existing_srt_content,
                logical_generated_content,
            ).strip()

        generated_content = serialize_srt_text(logical_generated_content)
        published_content = serialize_srt_text(logical_published_content)

        logging.info(f"Writing to output file: {output_path}")
        atomic_write_text(output_path, published_content)
    except Exception as e:
        logging.error(f"An error occurred while processing the canonical transcription run: {str(e)}", exc_info=True)
        raise

    logging.info("All files have been processed.")
    return OutputResult(
        resolved_path=output_path,
        generated_content=generated_content,
        published_content=published_content,
        merged=merged_existing_output,
    )

def generate_output(args, transcription_run):
    output_path = args.output or os.path.dirname(args.input)
    output_path = validate_output(output_path)
    merge_subtitles = args.merge
    return process_directory(output_path, transcription_run, merge_subtitles)
