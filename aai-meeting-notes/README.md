# aai-meeting-notes

`aai-meeting-notes` is a Go CLI for generating diarized meeting artifacts from a local audio or video file using AssemblyAI.

It writes:

- `<input-name>.srt` with speaker-labeled captions
- `<input-name>.txt` with main topics, tasks, and required follow-up

## Requirements

- Go 1.23 or newer
- `ffprobe` for media detection
- `ffmpeg` for audio extraction when the input is a video file
- `ASSEMBLYAI_API_KEY` set in the environment

## Build

```sh
go build ./cmd/aai-meeting-notes
```

## Use

```sh
export ASSEMBLYAI_API_KEY="your-key"
./aai-meeting-notes /path/to/meeting.mp4
```

The key must be exported. A plain shell assignment can still appear in `echo $ASSEMBLYAI_API_KEY`, but the CLI will not receive it unless it is exported:

```sh
export ASSEMBLYAI_API_KEY
```

By default, outputs are written beside the input file. Use `-out-dir` to choose another directory:

```sh
./aai-meeting-notes -out-dir ./notes /path/to/meeting.wav
```

## Useful Flags

- `-base-name NAME`: override output basename
- `-out-dir DIR`: write output files to `DIR`
- `-llm-model MODEL`: override the LLM Gateway model used for summary generation
- `-upload-timeout DURATION`: maximum time allowed for uploading audio, default `30m`
- `-skip-summary`: create only the `.srt`
- `-summary-only -transcript-id ID`: create only the `.txt` summary from an existing completed transcript
- `-keep-extracted-audio`: keep the temporary MP3 extracted from video
- `-extracted-audio-out PATH`: choose where extracted audio is written

## Notes

The CLI uses AssemblyAI pre-recorded transcription with speaker diarization enabled. It sends the API key as the raw `Authorization` header, with no `Bearer` prefix.
