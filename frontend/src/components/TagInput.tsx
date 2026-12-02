import { useQuery } from "@tanstack/react-query";
import { KeyboardEvent, useEffect, useId, useRef, useState } from "react";
import { api, pretty, Suggestion } from "../api";

type Props = {
  value: string;
  onChange: (value: string) => void;
  onSubmit?: (value: string, picked?: Suggestion) => void;
  placeholder?: string;
  /** restrict suggestions, e.g. "character" */
  category?: string;
  /** the whole input is one tag (true) or a booru query whose last word is completed */
  single?: boolean;
  autoFocus?: boolean;
  className?: string;
  ariaLabel?: string;
};

function lastWord(text: string): { head: string; word: string; negate: string } {
  const match = text.match(/^(.*?)(-?)([^\s()]*)$/s);
  if (!match) return { head: text, word: "", negate: "" };
  return { head: match[1], negate: match[2], word: match[3] };
}

/** Text input with tag autocomplete (arrow keys + enter/tab), used everywhere tags are typed. */
export function TagInput({
  value,
  onChange,
  onSubmit,
  placeholder,
  category,
  single = false,
  autoFocus,
  className,
  ariaLabel,
}: Props) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const listId = useId();
  const { head, word, negate } = single ? { head: "", word: value, negate: "" } : lastWord(value);
  const term = word.replace(/^(tag|general|character|artist|series):/, (m) => (category ? "" : m));
  const q = category ? `${category}:${term}` : term;
  const suggestions = useQuery({
    queryKey: ["autocomplete", q],
    queryFn: () => api<Suggestion[]>(`/api/autocomplete?q=${encodeURIComponent(q)}&limit=8`),
    enabled: open && term.replace(/^\w+:/, "").length >= 1,
    staleTime: 30_000,
  });
  const items = suggestions.data ?? [];
  useEffect(() => setActive(0), [q]);

  const pick = (item: Suggestion) => {
    const text = single ? item.name : `${head}${negate}${category ? "" : item.prefix}${item.name} `;
    onChange(single ? text : text);
    setOpen(single ? false : true);
    if (single) onSubmit?.(item.name, item);
    inputRef.current?.focus();
  };

  const onKey = (event: KeyboardEvent<HTMLInputElement>) => {
    if (open && items.length && (event.key === "ArrowDown" || event.key === "ArrowUp")) {
      event.preventDefault();
      setActive((a) => (a + (event.key === "ArrowDown" ? 1 : items.length - 1)) % items.length);
    } else if (open && items.length && (event.key === "Tab" || (event.key === "Enter" && term && !single))) {
      if (event.key === "Enter" && !event.shiftKey && items[active] && word === items[active].prefix + items[active].name) {
        return; // already complete: let Enter submit the form
      }
      event.preventDefault();
      pick(items[active]);
    } else if (event.key === "Escape") {
      setOpen(false);
    }
  };

  return (
    <div className={`tag-input ${className ?? ""}`}>
      <input
        ref={inputRef}
        value={value}
        role="combobox"
        aria-expanded={open && items.length > 0}
        aria-controls={open && items.length > 0 ? listId : undefined}
        aria-autocomplete="list"
        aria-label={ariaLabel ?? placeholder}
        placeholder={placeholder}
        autoFocus={autoFocus}
        autoComplete="off"
        spellCheck={false}
        onFocus={() => setOpen(true)}
        onBlur={() => window.setTimeout(() => setOpen(false), 150)}
        onChange={(event) => {
          onChange(event.target.value);
          setOpen(true);
        }}
        onKeyDown={(event) => {
          onKey(event);
          if (event.key === "Enter" && !event.defaultPrevented && onSubmit) {
            event.preventDefault();
            setOpen(false);
            onSubmit(value);
          }
        }}
      />
      {open && items.length > 0 && (
        <div id={listId} className="suggestions" role="listbox">
          {items.map((item, index) => (
            <button
              type="button"
              role="option"
              aria-selected={index === active}
              className={index === active ? "active" : ""}
              key={`${item.category}-${item.name}-${item.alias_of ?? ""}`}
              onMouseDown={(event) => event.preventDefault()}
              onClick={() => pick(item)}
            >
              <span>
                <i className={`dot cat-${item.category}`} />
                {pretty(item.name)}
                {item.alias_of && <em> ← {item.alias_of}</em>}
              </span>
              <small>
                {item.category} · {item.usage.toLocaleString()}
              </small>
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
