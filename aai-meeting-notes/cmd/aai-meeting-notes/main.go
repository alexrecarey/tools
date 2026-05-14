package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	defaultAPIBaseURL = "https://api.assemblyai.com"
	defaultLLMURL     = "https://llm-gateway.assemblyai.com/v1/chat/completions"
	defaultLLMModel   = "claude-sonnet-4-6"
)

type config struct {
	inputPath         string
	outputDir         string
	baseName          string
	apiKey            string
	apiBaseURL        string
	llmURL            string
	llmModel          string
	pollInterval      time.Duration
	timeout           time.Duration
	uploadTimeout     time.Duration
	maxChunkChars     int
	skipSummary       bool
	summaryOnly       bool
	transcriptID      string
	charsPerCaption   int
	keepExtracted     bool
	extractedAudioOut string
}

type assemblyClient struct {
	apiKey        string
	apiBaseURL    string
	llmURL        string
	uploadTimeout time.Duration
	httpClient    *http.Client
}

type uploadResponse struct {
	UploadURL string `json:"upload_url"`
}

type submitRequest struct {
	AudioURL      string   `json:"audio_url"`
	SpeechModels  []string `json:"speech_models"`
	SpeakerLabels bool     `json:"speaker_labels"`
}

type submitResponse struct {
	ID     string `json:"id"`
	Status string `json:"status"`
	Error  string `json:"error"`
}

type transcriptResponse struct {
	ID         string      `json:"id"`
	Status     string      `json:"status"`
	Error      string      `json:"error"`
	Text       string      `json:"text"`
	Utterances []utterance `json:"utterances"`
}

type utterance struct {
	Speaker string `json:"speaker"`
	Text    string `json:"text"`
	Start   int64  `json:"start"`
	End     int64  `json:"end"`
}

type llmRequest struct {
	Model       string       `json:"model"`
	Messages    []llmMessage `json:"messages"`
	MaxTokens   int          `json:"max_tokens"`
	Temperature float64      `json:"temperature,omitempty"`
}

type llmMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type llmResponse struct {
	Choices []struct {
		Message llmMessage `json:"message"`
	} `json:"choices"`
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error,omitempty"`
}

func main() {
	if err := run(context.Background(), os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
}

func run(ctx context.Context, args []string) error {
	cfg, err := parseFlags(args)
	if err != nil {
		return err
	}

	client := &assemblyClient{
		apiKey:        cfg.apiKey,
		apiBaseURL:    strings.TrimRight(cfg.apiBaseURL, "/"),
		llmURL:        cfg.llmURL,
		uploadTimeout: cfg.uploadTimeout,
		httpClient:    &http.Client{Timeout: cfg.uploadTimeout},
	}

	if cfg.summaryOnly {
		if cfg.transcriptID == "" {
			return errors.New("-summary-only requires -transcript-id")
		}
		transcript, err := client.getTranscript(ctx, cfg.transcriptID)
		if err != nil {
			return err
		}
		if transcript.Status != "completed" {
			return fmt.Errorf("transcript %s is %s, not completed", cfg.transcriptID, transcript.Status)
		}
		return writeSummary(ctx, cfg, client, transcript)
	}

	mediaPath, cleanup, err := prepareMedia(ctx, cfg)
	if err != nil {
		return err
	}
	defer cleanup()

	fmt.Fprintf(os.Stderr, "Uploading %s...\n", mediaPath)
	uploadURL, err := client.uploadFile(ctx, mediaPath)
	if err != nil {
		return err
	}

	fmt.Fprintln(os.Stderr, "Submitting transcription...")
	transcriptID, err := client.submitTranscript(ctx, uploadURL)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "Transcript ID: %s\n", transcriptID)

	transcript, err := client.pollTranscript(ctx, transcriptID, cfg.pollInterval, cfg.timeout)
	if err != nil {
		return err
	}

	if err := os.MkdirAll(cfg.outputDir, 0o755); err != nil {
		return fmt.Errorf("create output directory: %w", err)
	}

	srtPath := filepath.Join(cfg.outputDir, cfg.baseName+".srt")
	if err := os.WriteFile(srtPath, []byte(formatSRT(transcript.Utterances, cfg.charsPerCaption)), 0o644); err != nil {
		return fmt.Errorf("write srt: %w", err)
	}
	fmt.Fprintf(os.Stderr, "Wrote %s\n", srtPath)

	if cfg.skipSummary {
		return nil
	}
	return writeSummary(ctx, cfg, client, transcript)
}

func parseFlags(args []string) (config, error) {
	fs := flag.NewFlagSet("aai-meeting-notes", flag.ContinueOnError)
	fs.SetOutput(io.Discard)

	var cfg config
	fs.StringVar(&cfg.outputDir, "out-dir", "", "directory for generated files")
	fs.StringVar(&cfg.baseName, "base-name", "", "base filename for outputs, without extension")
	fs.StringVar(&cfg.apiBaseURL, "api-base-url", defaultAPIBaseURL, "AssemblyAI pre-recorded API base URL")
	fs.StringVar(&cfg.llmURL, "llm-url", defaultLLMURL, "AssemblyAI LLM Gateway chat completions URL")
	fs.StringVar(&cfg.llmModel, "llm-model", defaultLLMModel, "LLM Gateway model for the meeting summary")
	fs.DurationVar(&cfg.pollInterval, "poll-interval", 3*time.Second, "time between transcript status checks")
	fs.DurationVar(&cfg.timeout, "timeout", 2*time.Hour, "maximum time to wait for transcription")
	fs.DurationVar(&cfg.uploadTimeout, "upload-timeout", 30*time.Minute, "maximum time to allow for the audio upload")
	fs.IntVar(&cfg.maxChunkChars, "max-summary-chars", 120000, "maximum transcript characters per LLM Gateway summary call")
	fs.IntVar(&cfg.charsPerCaption, "chars-per-caption", 90, "soft maximum characters per SRT caption")
	fs.BoolVar(&cfg.skipSummary, "skip-summary", false, "write only the SRT file")
	fs.BoolVar(&cfg.summaryOnly, "summary-only", false, "write a summary from an existing transcript ID")
	fs.StringVar(&cfg.transcriptID, "transcript-id", "", "existing AssemblyAI transcript ID for -summary-only")
	fs.BoolVar(&cfg.keepExtracted, "keep-extracted-audio", false, "keep audio extracted from video files")
	fs.StringVar(&cfg.extractedAudioOut, "extracted-audio-out", "", "path for extracted audio when input is video")

	if err := fs.Parse(args); err != nil {
		return cfg, usageError(err)
	}

	cfg.apiKey = strings.TrimSpace(os.Getenv("ASSEMBLYAI_API_KEY"))
	if cfg.apiKey == "" {
		return cfg, errors.New("ASSEMBLYAI_API_KEY is not set in the process environment; export it before running this command")
	}
	if cfg.pollInterval <= 0 {
		return cfg, errors.New("-poll-interval must be greater than zero")
	}
	if cfg.timeout <= 0 {
		return cfg, errors.New("-timeout must be greater than zero")
	}
	if cfg.uploadTimeout <= 0 {
		return cfg, errors.New("-upload-timeout must be greater than zero")
	}
	if cfg.maxChunkChars < 10000 {
		return cfg, errors.New("-max-summary-chars must be at least 10000")
	}
	if cfg.charsPerCaption < 30 {
		return cfg, errors.New("-chars-per-caption must be at least 30")
	}

	remaining := fs.Args()
	if cfg.summaryOnly {
		if len(remaining) > 1 {
			return cfg, usageError(errors.New("too many arguments"))
		}
		if len(remaining) == 1 {
			cfg.inputPath = remaining[0]
		}
	} else {
		if len(remaining) != 1 {
			return cfg, usageError(errors.New("expected exactly one input audio or video file"))
		}
		cfg.inputPath = remaining[0]
		if _, err := os.Stat(cfg.inputPath); err != nil {
			return cfg, fmt.Errorf("read input file: %w", err)
		}
	}

	if cfg.outputDir == "" {
		if cfg.inputPath != "" {
			cfg.outputDir = filepath.Dir(cfg.inputPath)
		} else {
			cfg.outputDir = "."
		}
	}
	if cfg.baseName == "" {
		if cfg.inputPath != "" {
			cfg.baseName = strings.TrimSuffix(filepath.Base(cfg.inputPath), filepath.Ext(cfg.inputPath))
		} else if cfg.transcriptID != "" {
			cfg.baseName = cfg.transcriptID
		} else {
			cfg.baseName = "meeting-notes"
		}
	}

	return cfg, nil
}

func usageError(err error) error {
	return fmt.Errorf("%w\n\nusage: aai-meeting-notes [flags] <audio-or-video-file>\n\nrequired env: ASSEMBLYAI_API_KEY", err)
}

func prepareMedia(ctx context.Context, cfg config) (string, func(), error) {
	if err := requireExecutable("ffprobe"); err != nil {
		return "", func() {}, err
	}

	hasAudio, err := probeHasStream(ctx, cfg.inputPath, "a:0")
	if err != nil {
		return "", func() {}, err
	}
	if !hasAudio {
		return "", func() {}, errors.New("input has no audio stream")
	}

	hasVideo, err := probeHasStream(ctx, cfg.inputPath, "v:0")
	if err != nil {
		return "", func() {}, err
	}
	if !hasVideo {
		return cfg.inputPath, func() {}, nil
	}

	if err := requireExecutable("ffmpeg"); err != nil {
		return "", func() {}, err
	}

	outPath := cfg.extractedAudioOut
	cleanup := func() {}
	if outPath == "" {
		tmpDir, err := os.MkdirTemp("", "aai-meeting-notes-*")
		if err != nil {
			return "", func() {}, fmt.Errorf("create temp dir: %w", err)
		}
		outPath = filepath.Join(tmpDir, cfg.baseName+".mp3")
		cleanup = func() {
			if !cfg.keepExtracted {
				_ = os.RemoveAll(tmpDir)
			}
		}
	} else if err := os.MkdirAll(filepath.Dir(outPath), 0o755); err != nil {
		return "", func() {}, fmt.Errorf("create extracted audio directory: %w", err)
	}

	fmt.Fprintf(os.Stderr, "Video detected; extracting audio to %s...\n", outPath)
	cmd := exec.CommandContext(ctx, "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", cfg.inputPath, "-vn", "-ac", "1", "-ar", "16000", "-codec:a", "libmp3lame", "-b:a", "64k", outPath)
	var stderr bytes.Buffer
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		cleanup()
		return "", func() {}, fmt.Errorf("extract audio with ffmpeg: %w: %s", err, strings.TrimSpace(stderr.String()))
	}

	return outPath, cleanup, nil
}

func requireExecutable(name string) error {
	if _, err := exec.LookPath(name); err != nil {
		return fmt.Errorf("%s is required but was not found in PATH", name)
	}
	return nil
}

func probeHasStream(ctx context.Context, path string, selector string) (bool, error) {
	cmd := exec.CommandContext(ctx, "ffprobe", "-v", "error", "-select_streams", selector, "-show_entries", "stream=index", "-of", "csv=p=0", path)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return false, fmt.Errorf("inspect media with ffprobe: %w: %s", err, strings.TrimSpace(stderr.String()))
	}
	return strings.TrimSpace(stdout.String()) != "", nil
}

func (c *assemblyClient) uploadFile(ctx context.Context, path string) (string, error) {
	var parsed uploadResponse
	info, err := os.Stat(path)
	if err != nil {
		return "", fmt.Errorf("stat upload file: %w", err)
	}
	uploadCtx, cancel := context.WithTimeout(ctx, c.uploadTimeout)
	defer cancel()

	err = c.doWithRetry(uploadCtx, func() (*http.Request, error) {
		f, err := os.Open(path)
		if err != nil {
			return nil, err
		}
		req, err := http.NewRequestWithContext(uploadCtx, http.MethodPost, c.apiBaseURL+"/v2/upload", f)
		if err != nil {
			_ = f.Close()
			return nil, err
		}
		req.Header.Set("Authorization", c.apiKey)
		req.Header.Set("Content-Type", "application/octet-stream")
		req.ContentLength = info.Size()
		req.GetBody = func() (io.ReadCloser, error) { return os.Open(path) }
		return req, nil
	}, &parsed)
	if err != nil {
		return "", err
	}
	if parsed.UploadURL == "" {
		return "", errors.New("upload response did not include upload_url")
	}
	return parsed.UploadURL, nil
}

func (c *assemblyClient) submitTranscript(ctx context.Context, audioURL string) (string, error) {
	reqBody := submitRequest{
		AudioURL:      audioURL,
		SpeechModels:  []string{"universal-3-pro", "universal-2"},
		SpeakerLabels: true,
	}
	var parsed submitResponse
	if err := c.postJSON(ctx, c.apiBaseURL+"/v2/transcript", reqBody, &parsed); err != nil {
		return "", err
	}
	if parsed.Status == "error" {
		return "", fmt.Errorf("transcription submission failed: %s", parsed.Error)
	}
	if parsed.ID == "" {
		return "", errors.New("transcription submission did not return an id")
	}
	return parsed.ID, nil
}

func (c *assemblyClient) pollTranscript(ctx context.Context, transcriptID string, interval, timeout time.Duration) (transcriptResponse, error) {
	deadline := time.Now().Add(timeout)
	for {
		transcript, err := c.getTranscript(ctx, transcriptID)
		if err != nil {
			return transcriptResponse{}, err
		}
		switch transcript.Status {
		case "completed":
			if len(transcript.Utterances) == 0 {
				return transcript, errors.New("completed transcript has no utterances; speaker diarization may not have produced results")
			}
			return transcript, nil
		case "error":
			return transcriptResponse{}, fmt.Errorf("transcription failed: %s", transcript.Error)
		case "queued", "processing":
			if time.Now().After(deadline) {
				return transcriptResponse{}, fmt.Errorf("timed out waiting for transcript %s after %s", transcriptID, timeout)
			}
			fmt.Fprintf(os.Stderr, "Transcription %s...\n", transcript.Status)
			select {
			case <-ctx.Done():
				return transcriptResponse{}, ctx.Err()
			case <-time.After(interval):
			}
		default:
			return transcriptResponse{}, fmt.Errorf("unexpected transcript status %q", transcript.Status)
		}
	}
}

func (c *assemblyClient) getTranscript(ctx context.Context, transcriptID string) (transcriptResponse, error) {
	var parsed transcriptResponse
	err := c.doWithRetry(ctx, func() (*http.Request, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.apiBaseURL+"/v2/transcript/"+transcriptID, nil)
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", c.apiKey)
		return req, nil
	}, &parsed)
	return parsed, err
}

func writeSummary(ctx context.Context, cfg config, client *assemblyClient, transcript transcriptResponse) error {
	summaryPath := filepath.Join(cfg.outputDir, cfg.baseName+".txt")
	if err := os.MkdirAll(cfg.outputDir, 0o755); err != nil {
		return fmt.Errorf("create output directory: %w", err)
	}

	diarized := formatDiarizedTranscript(transcript)
	if strings.TrimSpace(diarized) == "" {
		diarized = transcript.Text
	}
	if strings.TrimSpace(diarized) == "" {
		return errors.New("transcript text is empty; cannot generate summary")
	}

	fmt.Fprintln(os.Stderr, "Generating meeting summary...")
	summary, err := client.summarizeTranscript(ctx, cfg.llmModel, diarized, cfg.maxChunkChars)
	if err != nil {
		return err
	}
	if err := os.WriteFile(summaryPath, []byte(strings.TrimSpace(summary)+"\n"), 0o644); err != nil {
		return fmt.Errorf("write summary: %w", err)
	}
	fmt.Fprintf(os.Stderr, "Wrote %s\n", summaryPath)
	return nil
}

func (c *assemblyClient) summarizeTranscript(ctx context.Context, model string, diarizedTranscript string, maxChunkChars int) (string, error) {
	chunks := splitTextByLines(diarizedTranscript, maxChunkChars)
	if len(chunks) == 1 {
		return c.summarizeChunk(ctx, model, chunks[0], false)
	}

	partials := make([]string, 0, len(chunks))
	for i, chunk := range chunks {
		fmt.Fprintf(os.Stderr, "Summarizing chunk %d/%d...\n", i+1, len(chunks))
		summary, err := c.summarizeChunk(ctx, model, chunk, true)
		if err != nil {
			return "", err
		}
		partials = append(partials, fmt.Sprintf("Chunk %d:\n%s", i+1, summary))
	}

	return c.summarizeChunk(ctx, model, strings.Join(partials, "\n\n"), false)
}

func (c *assemblyClient) summarizeChunk(ctx context.Context, model string, content string, partial bool) (string, error) {
	systemPrompt := "You produce concise meeting notes from diarized transcripts. Return Markdown only."
	userPrompt := `Create a meeting summary with exactly these sections:

# Meeting Summary
## Main Topics of Conversation
## Tasks from the Meeting
## Follow-up Required

Use bullet points under each section. Include owner names only when they are explicit in the transcript. If a section has no clear items, write "- None identified." Do not invent facts.`
	if partial {
		userPrompt = `Extract only the information visible in this transcript chunk using these sections:

# Partial Meeting Notes
## Main Topics of Conversation
## Tasks from the Meeting
## Follow-up Required

Use bullet points under each section. Include owner names only when explicit. If a section has no clear items, write "- None identified."`
	}

	reqBody := llmRequest{
		Model: model,
		Messages: []llmMessage{
			{Role: "system", Content: systemPrompt},
			{Role: "user", Content: userPrompt + "\n\nTranscript:\n" + content},
		},
		MaxTokens:   2000,
		Temperature: 0.2,
	}

	var parsed llmResponse
	if err := c.postJSON(ctx, c.llmURL, reqBody, &parsed); err != nil {
		return "", err
	}
	if parsed.Error != nil {
		return "", fmt.Errorf("llm gateway error: %s", parsed.Error.Message)
	}
	if len(parsed.Choices) == 0 || strings.TrimSpace(parsed.Choices[0].Message.Content) == "" {
		return "", errors.New("llm gateway response did not include summary content")
	}
	return parsed.Choices[0].Message.Content, nil
}

func (c *assemblyClient) postJSON(ctx context.Context, url string, payload any, out any) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	return c.doWithRetry(ctx, func() (*http.Request, error) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		req.Header.Set("Authorization", c.apiKey)
		req.Header.Set("Content-Type", "application/json")
		return req, nil
	}, out)
}

func (c *assemblyClient) doWithRetry(ctx context.Context, newRequest func() (*http.Request, error), out any) error {
	const maxAttempts = 5
	var lastErr error

	for attempt := 1; attempt <= maxAttempts; attempt++ {
		wait := retryDelay(attempt)
		retryable := true

		req, err := newRequest()
		if err != nil {
			return err
		}

		resp, err := c.httpClient.Do(req)
		if err != nil {
			lastErr = err
		} else {
			func() {
				defer resp.Body.Close()
				body, readErr := io.ReadAll(io.LimitReader(resp.Body, 10<<20))
				if readErr != nil {
					lastErr = readErr
					return
				}
				if resp.StatusCode >= 200 && resp.StatusCode < 300 {
					if out != nil && len(body) > 0 {
						lastErr = json.Unmarshal(body, out)
					} else {
						lastErr = nil
					}
					return
				}
				lastErr = fmt.Errorf("%s %s returned %s: %s", req.Method, req.URL, resp.Status, strings.TrimSpace(string(body)))
				retryable = resp.StatusCode == http.StatusTooManyRequests || resp.StatusCode >= 500
				if retryable {
					if retryAfter := parseRetryAfter(resp.Header.Get("Retry-After")); retryAfter > 0 {
						wait = retryAfter
					}
				}
			}()
		}

		if lastErr == nil {
			return nil
		}
		if attempt == maxAttempts || !retryable {
			break
		}

		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(wait):
		}
	}
	return lastErr
}

func retryDelay(attempt int) time.Duration {
	delay := time.Duration(1<<uint(attempt-1)) * time.Second
	if delay > 10*time.Second {
		return 10 * time.Second
	}
	return delay
}

func formatSRT(utterances []utterance, charsPerCaption int) string {
	var b strings.Builder
	index := 1
	for _, u := range utterances {
		text := normalizeWhitespace("Speaker " + u.Speaker + ": " + u.Text)
		if text == "" {
			continue
		}
		parts := splitCaptionText(text, charsPerCaption)
		if len(parts) == 0 {
			continue
		}
		start := u.Start
		end := u.End
		if end <= start {
			end = start + 1500
		}
		duration := end - start
		partDuration := duration / int64(len(parts))
		if partDuration <= 0 {
			partDuration = 1500
		}
		for i, part := range parts {
			partStart := start + int64(i)*partDuration
			partEnd := partStart + partDuration
			if i == len(parts)-1 {
				partEnd = end
			}
			fmt.Fprintf(&b, "%d\n%s --> %s\n%s\n\n", index, formatTimestamp(partStart), formatTimestamp(partEnd), part)
			index++
		}
	}
	return b.String()
}

func splitCaptionText(text string, maxChars int) []string {
	if len(text) <= maxChars {
		return []string{text}
	}
	words := strings.Fields(text)
	var parts []string
	var current strings.Builder
	for _, word := range words {
		if current.Len() == 0 {
			current.WriteString(word)
			continue
		}
		if current.Len()+1+len(word) > maxChars {
			parts = append(parts, current.String())
			current.Reset()
			current.WriteString(word)
			continue
		}
		current.WriteByte(' ')
		current.WriteString(word)
	}
	if current.Len() > 0 {
		parts = append(parts, current.String())
	}
	return parts
}

func formatTimestamp(ms int64) string {
	if ms < 0 {
		ms = 0
	}
	hours := ms / 3_600_000
	ms %= 3_600_000
	minutes := ms / 60_000
	ms %= 60_000
	seconds := ms / 1000
	millis := ms % 1000
	return fmt.Sprintf("%02d:%02d:%02d,%03d", hours, minutes, seconds, millis)
}

func formatDiarizedTranscript(transcript transcriptResponse) string {
	var b strings.Builder
	for _, u := range transcript.Utterances {
		text := normalizeWhitespace(u.Text)
		if text == "" {
			continue
		}
		fmt.Fprintf(&b, "[%s] Speaker %s: %s\n", formatTimestamp(u.Start), u.Speaker, text)
	}
	return b.String()
}

func normalizeWhitespace(s string) string {
	return strings.Join(strings.Fields(s), " ")
}

func splitTextByLines(text string, maxChars int) []string {
	if len(text) <= maxChars {
		return []string{text}
	}
	lines := strings.Split(text, "\n")
	var chunks []string
	var current strings.Builder
	for _, line := range lines {
		if current.Len() > 0 && current.Len()+len(line)+1 > maxChars {
			chunks = append(chunks, strings.TrimSpace(current.String()))
			current.Reset()
		}
		if len(line) > maxChars {
			for len(line) > maxChars {
				chunks = append(chunks, line[:maxChars])
				line = line[maxChars:]
			}
		}
		if line != "" {
			current.WriteString(line)
			current.WriteByte('\n')
		}
	}
	if strings.TrimSpace(current.String()) != "" {
		chunks = append(chunks, strings.TrimSpace(current.String()))
	}
	return chunks
}

func parseRetryAfter(header string) time.Duration {
	if header == "" {
		return 0
	}
	if seconds, err := strconv.Atoi(header); err == nil && seconds > 0 {
		return time.Duration(seconds) * time.Second
	}
	if t, err := http.ParseTime(header); err == nil {
		if d := time.Until(t); d > 0 {
			return d
		}
	}
	return 0
}
