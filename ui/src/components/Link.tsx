import type { ComponentPropsWithoutRef, MouseEvent } from "react";
import { href, isMemoryRouting, navigate, type Screen } from "../lib/router";

type Props = Omit<ComponentPropsWithoutRef<"a">, "href"> & {
  to: Screen;
  params?: Record<string, string | null | undefined>;
};

/** An in-app link: a real <a> in the local app (hash routes), routed in memory inside the host embed. */
export function Link({ to, params, onClick, ...rest }: Props) {
  const handle = (e: MouseEvent<HTMLAnchorElement>) => {
    onClick?.(e);
    if (e.defaultPrevented || !isMemoryRouting()) return;
    if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;
    e.preventDefault();
    navigate(to, params);
  };
  return <a href={href(to, params)} onClick={handle} {...rest} />;
}
