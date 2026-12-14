import { useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkBreaks from "remark-breaks";
import { IconCheck, IconCopy } from "@/components/icons";

// code block with a copy button (copies the block's text exactly)
function Pre(props: React.HTMLAttributes<HTMLPreElement>) {
  const ref = useRef<HTMLPreElement>(null);
  const [ok, setOk] = useState(false);
  return (
    <div className="relative group">
      <pre ref={ref} {...props} />
      <button
        type="button"
        aria-label={ok ? "copied" : "copy code"}
        title={ok ? "copied" : "copy code"}
        onClick={() => {
          navigator.clipboard?.writeText(ref.current?.innerText ?? "").then(() => {
            setOk(true);
            setTimeout(() => setOk(false), 1400);
          }).catch(() => {});
        }}
        className="absolute top-2 right-2 flex h-8 w-8 items-center justify-center rounded-md border border-faint bg-panel text-muted hover:text-fg cursor-pointer opacity-100 md:opacity-0 md:group-hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-teal/80 transition-opacity"
      >
        {ok ? <IconCheck size={15} /> : <IconCopy size={15} />}
      </button>
    </div>
  );
}

// Renders model answers (bold, lists, headings, code, tables) in the app's
// type system instead of showing raw **asterisks**.
export function Markdown({ text, size = 15 }: { text: string; size?: number }) {
  return (
    <div className="md text-fg" style={{ fontSize: `${size}px`, lineHeight: 1.65 }}>
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkBreaks]}   // keep single line breaks (poems, addresses)
        components={{
          a: ({ node, ...p }) => <a {...p} target="_blank" rel="noreferrer noopener" />,
          pre: ({ node, ...p }) => <Pre {...p} />,
        }}
      >
        {text}
      </ReactMarkdown>
    </div>
  );
}
