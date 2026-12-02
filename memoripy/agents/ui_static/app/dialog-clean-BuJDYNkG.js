import{At as e,vt as t}from"./index-BZe8F3Jc.js";var n=e(),r=t();function i({open:e,defaultOpen:t,onOpenChange:n,trigger:i,title:a,description:o,size:u=`md`,width:d,initialFocus:f,contained:p,children:m,footer:h,closeOnBackdrop:g=!0,closeButton:_=!0,closeLabel:v=`Close`,...y}){let[b,x,S]=c(e,t,n);return(0,r.jsxs)(r.Fragment,{children:[l(i,b,x,S),(0,r.jsx)(s,{...y,open:b,onDismiss:()=>x(!1),title:a,description:o,size:u,width:d,initialFocus:f,contained:p,closeOnBackdrop:g,opener:S,close:_?{label:v,onClick:()=>x(!1)}:void 0,footer:h,children:m})]})}function a({open:e,defaultOpen:t,onOpenChange:i,trigger:a,title:o,description:u,size:d=`sm`,width:f,initialFocus:p,contained:m,children:h,confirmLabel:g=`Confirm`,cancelLabel:_=`Cancel`,onConfirm:v,onCancel:y,danger:b,...x}){let[S,C,w]=c(e,t,i),[T,E]=(0,n.useState)(!1),D=(0,n.useRef)(null),O=()=>{T||(y?.(),C(!1))},k=async()=>{if(T)return;let e=v?.();if(!e||typeof e.then!=`function`)return C(!1);E(!0);try{await e,C(!1)}catch{}finally{E(!1)}};return(0,r.jsxs)(r.Fragment,{children:[l(a,S,C,w),(0,r.jsx)(s,{...x,alert:!0,open:S,onDismiss:O,title:o,description:u,size:d,width:f,initialFocus:p??D,contained:m,closeOnBackdrop:!1,busy:T,opener:w,footer:(0,r.jsxs)(r.Fragment,{children:[(0,r.jsx)(`button`,{ref:D,type:`button`,className:`ui-dlgc__btn`,disabled:T,onClick:O,children:_}),(0,r.jsxs)(`button`,{type:`button`,className:`ui-dlgc__btn`,"data-tone":b?`danger`:`primary`,"data-busy":T||void 0,"aria-disabled":T||void 0,onClick:k,children:[(0,r.jsx)(`span`,{className:`ui-dlgc__btn-label`,children:g}),T&&(0,r.jsx)(`span`,{className:`ui-dlgc__spin`,"aria-hidden":`true`})]})]}),children:h})]})}var o=200;function s({open:e,onDismiss:t,title:i,description:a,size:s=`md`,width:c,initialFocus:l,contained:f,closeOnBackdrop:p,opener:g,alert:_,busy:x,close:S,footer:C,children:w,className:T,style:E,...D}){let O=(0,n.useId)(),k=`${O}-title`,A=`${O}-desc`,j=(0,n.useRef)(null),M=(0,n.useRef)(null),N=(0,n.useRef)(t);N.current=t;let P=(0,n.useRef)(x);P.current=x;let F=(0,n.useRef)(e),[I,L]=(0,n.useState)(e),[R,z]=(0,n.useState)(!1),[B,V]=(0,n.useState)(e);e!==B&&(V(e),e?(L(!0),z(!1)):I&&z(!0)),(0,n.useEffect)(()=>{if(!R)return;let e=window.setTimeout(()=>{L(!1),z(!1)},d()?0:o);return()=>window.clearTimeout(e)},[R]),(0,n.useLayoutEffect)(()=>{let e=j.current;if(!I||!e)return;let t=g.current??document.activeElement;g.current=null;let n=!f;e.open||(n?e.showModal():e.show()),n&&v(),(n||!F.current)&&(l?.current??e.querySelector(`[data-autofocus]`)??m(e.querySelector(`.ui-dlgc__body`))??m(e.querySelector(`.ui-dlgc__foot`))??m(e)??M.current)?.focus({preventScroll:!0}),F.current=!1;let r=e=>{e.preventDefault(),P.current||N.current()},i=()=>{if(!e.open){if(!P.current)return N.current();n?e.showModal():e.show()}},a=t=>{t.key===`Escape`&&(t.stopPropagation(),!n&&!t.defaultPrevented&&r(t)),t.key===`Tab`&&!n&&h(t,e)};return e.addEventListener(`cancel`,r),e.addEventListener(`close`,i),e.addEventListener(`keydown`,a),()=>{e.removeEventListener(`cancel`,r),e.removeEventListener(`close`,i),e.removeEventListener(`keydown`,a);let o=e.contains(document.activeElement);e.open&&e.close(),n&&y();let s=document.activeElement;t?.isConnected&&(o||!s||s===document.body)&&t.focus({preventScroll:!0})}},[I]);let H=(0,n.useRef)(!1),U=e=>{let t=H.current&&e.target===e.currentTarget;if(H.current=!1,t&&!R){if(p&&!x)return N.current();d()||M.current?.animate([{transform:`scale(1)`},{transform:`scale(1.012)`},{transform:`scale(1)`}],{duration:240,easing:`ease-out`})}};if(!I)return null;let W=c==null?void 0:{"--ui-dlgc-w":typeof c==`number`?`${c}px`:c};return(0,r.jsxs)(`dialog`,{...D,ref:j,className:[`ui-dlgc`,T].filter(Boolean).join(` `),style:E,role:_?`alertdialog`:D.role,"aria-modal":f?!0:void 0,"aria-labelledby":k,"aria-describedby":u(a)?A:D[`aria-describedby`],"aria-busy":x||void 0,"data-contained":f||void 0,"data-leaving":R||void 0,onPointerDown:e=>H.current=e.target===e.currentTarget,onClick:U,children:[(0,r.jsx)(`style`,{href:`ui-dialog-clean`,precedence:`default`,children:b}),(0,r.jsxs)(`div`,{ref:M,className:`ui-dlgc__panel`,"data-size":s,"data-alert":_||void 0,tabIndex:-1,style:W,children:[(0,r.jsxs)(`div`,{className:`ui-dlgc__head`,children:[(0,r.jsxs)(`div`,{className:`ui-dlgc__heading`,children:[(0,r.jsx)(`h2`,{className:`ui-dlgc__title`,id:k,children:i}),u(a)&&(0,r.jsx)(`p`,{className:`ui-dlgc__desc`,id:A,children:a})]}),S&&(0,r.jsx)(`button`,{type:`button`,className:`ui-dlgc__close`,"aria-label":S.label,title:S.label,onClick:S.onClick,children:(0,r.jsx)(`svg`,{viewBox:`0 0 24 24`,fill:`none`,"aria-hidden":`true`,focusable:`false`,children:(0,r.jsx)(`path`,{d:`M18 6L6.00081 17.9992M17.9992 18L6 6.00085`,stroke:`currentColor`,strokeWidth:`1.9`,strokeLinecap:`round`,strokeLinejoin:`round`})})})]}),u(w)&&(0,r.jsx)(`div`,{className:`ui-dlgc__body`,children:w}),u(C)&&(0,r.jsx)(`div`,{className:`ui-dlgc__foot`,children:C})]})]})}function c(e,t,r){let[i,a]=(0,n.useState)(t??!1),o=(0,n.useRef)(null),s=e!==void 0,c=s?e:i;return[c,e=>{e!==c&&(s||a(e),r?.(e))},o]}function l(e,t,r,i){return(0,n.isValidElement)(e)?(0,n.cloneElement)(e,{"aria-haspopup":`dialog`,"aria-expanded":t,onClick:t=>{e.props.onClick?.(t),t.defaultPrevented||(i.current=t.currentTarget,r(!0))}}):null}var u=e=>e!=null&&typeof e!=`boolean`&&e!==``,d=()=>typeof window<`u`&&window.matchMedia?.(`(prefers-reduced-motion: reduce)`).matches,f=`input, textarea, select, button, [href], [tabindex], [contenteditable='true']`,p=e=>e?[...e.querySelectorAll(f)].filter(e=>e.tabIndex>=0&&!e.disabled&&e.getClientRects().length>0):[],m=e=>p(e)[0]??null;function h(e,t){let n=p(t);if(!n.length)return e.preventDefault();let r=n[0],i=n[n.length-1],a=document.activeElement,o=!a||!n.includes(a);e.shiftKey&&(a===r||o)?(e.preventDefault(),i.focus()):!e.shiftKey&&(a===i||o)&&(e.preventDefault(),r.focus())}var g=0,_=null;function v(){if(g++>0)return;let e=document.documentElement,t=window.innerWidth-e.clientWidth;_={overflow:e.style.overflow,gutter:e.style.scrollbarGutter},e.style.overflow=`hidden`,t>0&&(e.style.scrollbarGutter=`stable`)}function y(){if(--g>0||!_)return;g=0;let e=document.documentElement;e.style.overflow=_.overflow,e.style.scrollbarGutter=_.gutter,_=null}var b=`
/* Colors and motion as variables – override them on .ui-dlgc (see Theming in the docs) */
.ui-dlgc {
  --ui-dlgc-scrim: rgba(0, 0, 0, 0.16);
  --ui-dlgc-surface: var(--aui-overlay, var(--aui-surface, #ffffff));
  --ui-dlgc-strong: var(--aui-ink, #000000);
  --ui-dlgc-ink: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-dlgc-text: rgba(0, 0, 0, 0.61);
  --ui-dlgc-icon: var(--aui-muted, rgba(0, 0, 0, 0.45));
  --ui-dlgc-line: var(--aui-border, rgba(0, 0, 0, 0.07));
  --ui-dlgc-wash: rgba(0, 0, 0, 0.04);
  --ui-dlgc-shadow: var(--aui-shadow-popover, 0 0 0 0.5px var(--aui-border-strong, rgba(0, 0, 0, 0.1)), 0 24px 48px -12px rgba(0, 0, 0, 0.22), 0 4px 12px -4px rgba(0, 0, 0, 0.06));
  --ui-dlgc-btn: var(--aui-surface, #ffffff);
  --ui-dlgc-btn-shadow: 0 0 0 0.5px var(--aui-border, rgba(0, 0, 0, 0.06)), 0 1px 1px -1px rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-dlgc-btn-shadow-hover: 0 0 0 0.5px var(--aui-border-strong, rgba(0, 0, 0, 0.1)), 0 1px 1px -1px rgba(0, 0, 0, 0.12), 0 1px 3px 0 rgba(0, 0, 0, 0.07);
  --ui-dlgc-solid: var(--aui-primary, rgba(0, 0, 0, 0.88));
  --ui-dlgc-solid-hover: rgba(0, 0, 0, 0.8);
  --ui-dlgc-on-solid: var(--aui-on-primary, #fcfcfc);
  --ui-dlgc-danger: var(--aui-danger, #c4320a);
  --ui-dlgc-danger-bg: rgba(240, 68, 56, 0.08);
  --ui-dlgc-danger-bg-hover: rgba(240, 68, 56, 0.13);
  --ui-dlgc-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  --ui-dlgc-ease: var(--aui-ease, cubic-bezier(0.22, 1, 0.36, 1));

  /* The layer: the whole window (or its frame when contained), dimmed, the card in the middle */
  position: fixed;
  inset: 0;
  z-index: 1000;
  display: flex;
  align-items: center;
  justify-content: center;
  box-sizing: border-box;
  width: 100%;
  height: 100%;
  max-width: none;
  max-height: none;
  margin: 0;
  padding: 24px 16px;
  border: 0;
  background: var(--ui-dlgc-scrim);
  color: var(--ui-dlgc-ink);
  overflow: hidden;
  overscroll-behavior: contain;
  container: ui-dlgc / size;
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  line-height: 20px;
  font-weight: 400;
  text-align: start;
  -webkit-font-smoothing: antialiased;
  animation: ui-dlgc-scrim 180ms ease both;
}
.ui-dlgc:not([open]) { display: none; }
.ui-dlgc::backdrop { background: transparent; }
.ui-dlgc[data-contained] { position: absolute; z-index: 70; }
.ui-dlgc *, .ui-dlgc *::before, .ui-dlgc *::after { box-sizing: border-box; }

/* The card: white with a 0.5px edge and a soft drop; the header and the actions stay, the content scrolls */
.ui-dlgc__panel {
  --ui-dlgc-w: 480px;
  position: relative;
  display: flex;
  flex-direction: column;
  width: var(--ui-dlgc-w);
  max-width: 100%;
  max-height: 100%;
  min-height: 0;
  border-radius: calc(var(--aui-radius-lg, 10px) + 4px);
  background: var(--ui-dlgc-surface);
  box-shadow: var(--ui-dlgc-shadow);
  /* Normally only the content scrolls; when even the title and the actions don't fit (a short frame, a phone on its
     side) the whole card scrolls, so the actions stay reachable */
  overflow: hidden auto;
  animation: ui-dlgc-in 240ms var(--ui-dlgc-ease) both;
}
.ui-dlgc__panel[data-size="sm"] { --ui-dlgc-w: 400px; }
.ui-dlgc__panel[data-size="lg"] { --ui-dlgc-w: 720px; }
.ui-dlgc__panel:focus { outline: none; }

/* Title and quiet line; the × sits on the title's first line */
.ui-dlgc__head {
  display: flex;
  flex: none;
  align-items: flex-start;
  gap: 12px;
  padding-block: 16px 0;
  padding-inline: 20px 12px;
}
.ui-dlgc__head:not(:has(.ui-dlgc__close)) { padding-inline-end: 20px; }
.ui-dlgc__head:last-child { padding-bottom: 20px; }
.ui-dlgc__panel[data-alert] .ui-dlgc__head { padding-top: 20px; }
.ui-dlgc__heading { display: grid; flex: 1; gap: 4px; min-width: 0; }
.ui-dlgc__title { margin: 0; font-size: 15px; line-height: 22px; font-weight: 500; letter-spacing: -0.005em; color: var(--ui-dlgc-strong); overflow-wrap: anywhere; }
.ui-dlgc__desc { margin: 0; color: var(--ui-dlgc-text); overflow-wrap: anywhere; }

.ui-dlgc__close {
  position: relative;
  display: grid;
  flex: none;
  place-items: center;
  width: 28px;
  height: 28px;
  margin: -3px 0 0;
  padding: 0;
  border: 0;
  border-radius: var(--aui-radius, 6px);
  background: transparent;
  color: var(--ui-dlgc-icon);
  cursor: pointer;
  -webkit-tap-highlight-color: transparent;
  transition: background-color 140ms ease, color 140ms ease, transform 160ms var(--ui-dlgc-ease);
}
.ui-dlgc__close svg { display: block; width: 15px; height: 15px; }
.ui-dlgc__close:hover { background: var(--ui-dlgc-wash); color: var(--ui-dlgc-ink); }
.ui-dlgc__close:active { transform: scale(0.94); }

/*
 * The content scrolls between the fixed header and footer. A hairline shows at the top once it is scrolled and at
 * the bottom while there is more – drawn by covers that scroll along with the content, so no script is needed
 */
.ui-dlgc__body {
  flex: 1 1 auto;
  min-height: 0;
  padding: 12px 20px 20px;
  overflow: auto;
  overscroll-behavior: contain;
  overflow-wrap: anywhere;
  background:
    linear-gradient(var(--ui-dlgc-surface) 0 0) top / 100% 2px no-repeat local,
    linear-gradient(var(--ui-dlgc-surface) 0 0) bottom / 100% 2px no-repeat local,
    linear-gradient(var(--ui-dlgc-line) 0 0) top / 100% 1px no-repeat scroll,
    linear-gradient(var(--ui-dlgc-line) 0 0) bottom / 100% 1px no-repeat scroll,
    var(--ui-dlgc-surface);
}

/* The actions, aligned to the end; they wrap onto a second line rather than squeezing */
.ui-dlgc__foot {
  display: flex;
  flex: none;
  flex-wrap: wrap;
  align-items: center;
  justify-content: flex-end;
  gap: 8px;
  padding: 0 16px 16px;
}
.ui-dlgc__body + .ui-dlgc__foot { padding-top: 0; }
.ui-dlgc__head + .ui-dlgc__foot { padding-top: 20px; }

/* AlertDialog's own two buttons – the clean Button's secondary, dark chip and red fill */
.ui-dlgc__btn {
  position: relative;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  height: 28px;
  min-width: 0;
  max-width: 100%;
  margin: 0;
  padding: 0 10px;
  border: 0;
  border-radius: var(--aui-radius, 6px);
  background: var(--ui-dlgc-btn);
  box-shadow: var(--ui-dlgc-btn-shadow);
  color: var(--ui-dlgc-strong);
  font: inherit;
  font-weight: 500;
  white-space: nowrap;
  cursor: pointer;
  -webkit-tap-highlight-color: transparent;
  transition: background-color 140ms ease, box-shadow 140ms ease, color 140ms ease, transform 160ms var(--ui-dlgc-ease), opacity 140ms ease;
}
.ui-dlgc__btn:hover:not(:disabled) { box-shadow: var(--ui-dlgc-btn-shadow-hover); }
.ui-dlgc__btn[data-tone="primary"] { background: var(--ui-dlgc-solid); box-shadow: none; color: var(--ui-dlgc-on-solid); }
.ui-dlgc__btn[data-tone="primary"]:hover { background: var(--ui-dlgc-solid-hover); box-shadow: none; }
.ui-dlgc__btn[data-tone="danger"] { background: var(--ui-dlgc-danger-bg); box-shadow: none; color: var(--ui-dlgc-danger); }
.ui-dlgc__btn[data-tone="danger"]:hover { background: var(--ui-dlgc-danger-bg-hover); box-shadow: none; }
.ui-dlgc__btn:active:not(:disabled):not([data-busy]) { transform: scale(0.97); }
.ui-dlgc__btn:disabled { opacity: 0.4; cursor: default; }
.ui-dlgc__btn-label { overflow: hidden; text-overflow: ellipsis; }
/* Busy: the label keeps the width, a small arc turns in its place */
.ui-dlgc__btn[data-busy] { cursor: progress; }
.ui-dlgc__btn[data-busy] .ui-dlgc__btn-label { visibility: hidden; }
.ui-dlgc__spin {
  position: absolute;
  inset: 0;
  width: 14px;
  height: 14px;
  margin: auto;
  border: 1.5px solid currentColor;
  border-inline-end-color: transparent;
  border-radius: 50%;
  animation: ui-dlgc-turn 700ms linear infinite;
}

.ui-dlgc :is(.ui-dlgc__close, .ui-dlgc__btn):focus-visible {
  outline: 2px solid var(--ui-dlgc-focus);
  outline-offset: 2px;
}

/* The way out: the backdrop fades, the card shrinks a little as it goes */
.ui-dlgc[data-leaving] { pointer-events: none; animation: ui-dlgc-scrim-out ${o}ms ease both; }
.ui-dlgc[data-leaving] .ui-dlgc__panel { animation: ui-dlgc-out 150ms ease-in both; }

@keyframes ui-dlgc-scrim { from { background-color: transparent; } }
@keyframes ui-dlgc-scrim-out { to { background-color: transparent; } }
@keyframes ui-dlgc-in { from { opacity: 0; transform: translateY(6px) scale(0.97); } }
@keyframes ui-dlgc-out { to { opacity: 0; transform: scale(0.98); } }
@keyframes ui-dlgc-sheet-in { from { transform: translateY(100%); } }
@keyframes ui-dlgc-sheet-out { to { transform: translateY(100%); } }
@keyframes ui-dlgc-turn { to { transform: rotate(1turn); } }

/*
 * Phones (or a narrow frame): a sheet from the bottom – full width, the actions within the thumb's reach and above
 * the home bar, the content scrolling under the title
 */
@container ui-dlgc (max-width: 520px) {
  .ui-dlgc__panel {
    /* Out over the layer's padding to the edges and the bottom; at least 40px of backdrop stay above it */
    width: calc(100% + 32px);
    max-width: none;
    max-height: calc(100% + 8px);
    margin: auto -16px -24px;
    border-end-start-radius: 0;
    border-end-end-radius: 0;
    animation: ui-dlgc-sheet-in 320ms var(--ui-dlgc-ease) both;
  }
  .ui-dlgc__foot, .ui-dlgc__head:last-child { padding-bottom: max(16px, env(safe-area-inset-bottom)); }
  .ui-dlgc__panel[data-alert] .ui-dlgc__btn { flex: 1 1 0; }
  .ui-dlgc[data-leaving] .ui-dlgc__panel { animation: ui-dlgc-sheet-out ${o}ms cubic-bezier(0.4, 0, 1, 1) both; }
}

/* Touch screens: bigger targets – the look stays */
@media (pointer: coarse) {
  .ui-dlgc__btn { height: 36px; padding: 0 14px; }
  .ui-dlgc__close { width: 32px; height: 32px; margin: -5px -2px 0 0; }
}

@media (prefers-reduced-motion: reduce) {
  .ui-dlgc, .ui-dlgc__panel, .ui-dlgc[data-leaving], .ui-dlgc[data-leaving] .ui-dlgc__panel { animation-duration: 1ms; }
  .ui-dlgc__spin { animation-duration: 1.6s; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-dlgc {
  --ui-dlgc-scrim: rgba(0, 0, 0, 0.5);
  --ui-dlgc-surface: var(--aui-overlay, var(--aui-surface, #1b1b1e));
  --ui-dlgc-strong: var(--aui-ink, #ffffff);
  --ui-dlgc-ink: var(--aui-ink, rgba(255, 255, 255, 0.9));
  --ui-dlgc-text: rgba(255, 255, 255, 0.62);
  --ui-dlgc-icon: var(--aui-muted, rgba(255, 255, 255, 0.46));
  --ui-dlgc-line: var(--aui-border, rgba(255, 255, 255, 0.08));
  --ui-dlgc-wash: rgba(255, 255, 255, 0.06);
  --ui-dlgc-shadow: var(--aui-shadow-popover, 0 0 0 0.5px var(--aui-border-strong, rgba(255, 255, 255, 0.14)), 0 24px 48px -12px rgba(0, 0, 0, 0.6));
  --ui-dlgc-btn: #232326;
  --ui-dlgc-btn-shadow: 0 0 0 0.5px var(--aui-border, rgba(255, 255, 255, 0.12)), 0 1px 2px rgba(0, 0, 0, 0.4);
  --ui-dlgc-btn-shadow-hover: 0 0 0 0.5px var(--aui-border-strong, rgba(255, 255, 255, 0.18)), 0 1px 3px rgba(0, 0, 0, 0.45);
  --ui-dlgc-solid: var(--aui-primary, rgba(255, 255, 255, 0.9));
  --ui-dlgc-solid-hover: rgba(255, 255, 255, 0.82);
  --ui-dlgc-on-solid: var(--aui-on-primary, #161618);
  --ui-dlgc-danger: var(--aui-danger, #ff8a7a);
  --ui-dlgc-danger-bg: rgba(255, 107, 95, 0.14);
  --ui-dlgc-danger-bg-hover: rgba(255, 107, 95, 0.2);
  --ui-dlgc-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
  color-scheme: dark;
}

/* Hover of the dark chip follows its fill – also a brand color from --aui-primary */
@supports (color: color-mix(in srgb, red 50%, transparent)) {
  .ui-dlgc { --ui-dlgc-solid-hover: color-mix(in srgb, var(--ui-dlgc-solid) 91%, transparent); }
}
`;export{i as n,a as t};