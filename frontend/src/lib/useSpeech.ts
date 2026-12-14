import { useCallback, useEffect, useRef, useState } from "react";

// Browser speech-to-text (Web Speech API: Chrome / Edge). `supported` is false
// elsewhere, and the mic button is simply not shown.
export function useSpeech(onText: (text: string) => void) {
  const Rec = typeof window !== "undefined"
    ? ((window as any).SpeechRecognition || (window as any).webkitSpeechRecognition)
    : undefined;
  const [listening, setListening] = useState(false);
  const rec = useRef<any>(null);
  const cb = useRef(onText);
  cb.current = onText;

  const stop = useCallback(() => {
    rec.current?.stop();
    setListening(false);
  }, []);

  const start = useCallback(() => {
    if (!Rec) return;
    const r = new Rec();
    r.lang = navigator.language || "en-US";
    r.interimResults = false;
    r.continuous = false;
    r.onresult = (e: any) => {
      const text = Array.from(e.results).map((x: any) => x[0].transcript).join(" ").trim();
      if (text) cb.current(text);
    };
    r.onend = () => setListening(false);
    r.onerror = () => setListening(false);
    rec.current = r;
    setListening(true);
    r.start();
  }, [Rec]);

  useEffect(() => () => rec.current?.abort?.(), []);
  return { supported: !!Rec, listening, start, stop };
}
