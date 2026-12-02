import{A as e,At as t,B as n,C as r,D as i,Dt as a,K as o,N as s,Ot as c,P as l,S as u,U as d,V as f,W as p,Y as m,_ as h,ft as g,h as _,n as v,r as y,v as b,vt as x,w as S,wt as C,x as w,yt as T}from"./index-BZe8F3Jc.js";import{t as E}from"./ProjectPicker-BFlYnvrY.js";import{t as D}from"./text-field-clean-jAjTv1VK.js";import{t as O}from"./thinking-loader-clean-8XCs3F1t.js";var k=t(),A=x();function j({pack:t,baseline:n,baselineLabel:r,eyebrow:i=`Context handed to the agent`,rawNoun:a=`raw history`}){if(!(n>t))return(0,A.jsxs)(`section`,{className:`tokens`,"aria-label":`Context size`,children:[(0,A.jsx)(`div`,{className:`tokens__hero`,children:(0,A.jsxs)(`div`,{children:[(0,A.jsx)(`p`,{className:`tokens__eyebrow`,children:i}),(0,A.jsxs)(`p`,{className:`tokens__big`,children:[e(t),(0,A.jsx)(`span`,{className:`tokens__unit`,children:` tokens`})]})]})}),(0,A.jsx)(`p`,{className:`muted tokens__none`,children:n>0?`${r}: ${e(n)} tokens. The comparison means more once there is more history.`:`Once there is ${a} to compare, this shows how much smaller the pack is.`})]});let o=Math.max(n,t,1),s=n>0?n/Math.max(t,1):0,c=n>0?Math.max(0,(1-t/n)*100):0,l=Math.max(.35,t/o*100),d=c>=99.5?2:1,f=10**d;return(0,A.jsxs)(`section`,{className:`tokens`,"aria-label":`Context size compared with the raw history`,children:[(0,A.jsxs)(`div`,{className:`tokens__hero`,children:[(0,A.jsxs)(`div`,{children:[(0,A.jsx)(`p`,{className:`tokens__eyebrow`,children:i}),(0,A.jsxs)(`p`,{className:`tokens__big`,children:[(0,A.jsx)(u,{value:Math.floor(c*f)/f,format:{maximumFractionDigits:d,minimumFractionDigits:d}}),(0,A.jsx)(`span`,{className:`tokens__unit`,children:`% smaller`})]})]}),s>=2&&(0,A.jsxs)(`p`,{className:`tokens__ratio`,children:[(0,A.jsxs)(`strong`,{children:[s>=100?e(s):s.toFixed(+(s<10)),`×`]}),` fewer tokens`]})]}),(0,A.jsxs)(`div`,{className:`tokens__rows`,children:[(0,A.jsxs)(`div`,{className:`tokens__row`,children:[(0,A.jsxs)(`div`,{className:`tokens__label`,children:[(0,A.jsx)(`span`,{children:`Memoripy pack`}),(0,A.jsxs)(`span`,{className:`tokens__num`,children:[e(t),` tokens`]})]}),(0,A.jsx)(`div`,{className:`tokens__track`,children:(0,A.jsx)(`div`,{className:`tokens__bar tokens__bar--pack`,style:{width:`${l}%`}})})]}),(0,A.jsxs)(`div`,{className:`tokens__row`,children:[(0,A.jsxs)(`div`,{className:`tokens__label`,children:[(0,A.jsx)(`span`,{title:r,children:r}),(0,A.jsxs)(`span`,{className:`tokens__num`,children:[e(n),` tokens`]})]}),(0,A.jsx)(`div`,{className:`tokens__track`,children:(0,A.jsx)(`div`,{className:`tokens__bar tokens__bar--base`,style:{width:`100%`}})})]})]}),(0,A.jsx)(M,{pack:t,baseline:o,rawNoun:a})]})}function M({pack:t,baseline:n,rawNoun:r}){let i=Math.max(1,Math.round(t/n*320));return(0,A.jsxs)(`div`,{className:`tokens__grid`,"aria-hidden":`true`,children:[Array.from({length:320},(e,t)=>(0,A.jsx)(`span`,{className:t<i?`is-lit`:void 0,style:{animationDelay:`${Math.min(t,120)*6}ms`}},t)),(0,A.jsxs)(`p`,{className:`tokens__gridnote`,children:[`Each square is `,e(Math.round(n/320)),` tokens of `,r,`; the lit `,i===1?`square is`:`${i} squares are`,` the pack.`]})]})}function N({name:e,summary:t,icon:n,status:r,args:i,result:a,error:o,startedAt:s,duration:c,defaultOpen:l=!1,open:u,onOpenChange:d,openOnError:f=!0,onRetry:p,maxCodeHeight:m=220,className:h}){let g=(0,k.useId)(),[_,v]=(0,k.useState)(l),y=u??_,b=e=>{u===void 0&&v(e),d?.(e)},[x,S]=(0,k.useState)(r),[C,w]=(0,k.useState)(!1);r!==x&&(S(r),u===void 0&&f&&(r===`error`&&!_?(v(!0),w(!0)):x===`error`&&C&&(v(!1),w(!1))));let T=H(r===`running`,s,!1),E=r===`running`?T??0:c??T,D=r===`running`?`${e} running`:r===`success`?`${e} finished`:`${e} failed${o?`: ${o}`:``}`;return(0,A.jsxs)(`div`,{className:[`ui-tclc`,h].filter(Boolean).join(` `),"data-status":r,"data-open":y||void 0,children:[(0,A.jsx)(`style`,{href:`ui-tool-call-clean`,precedence:`default`,children:J}),(0,A.jsx)(`span`,{className:`ui-tclc-sr`,role:`status`,"aria-live":`polite`,children:D}),(0,A.jsxs)(`button`,{type:`button`,className:`ui-tclc__head`,"aria-expanded":y,"aria-controls":`${g}-body`,onClick:()=>{w(!1),b(!y)},children:[(0,A.jsx)(`span`,{className:`ui-tclc__icon`,"aria-hidden":`true`,children:n??(0,A.jsx)(V,{})}),(0,A.jsxs)(`span`,{className:`ui-tclc__main`,children:[(0,A.jsx)(`code`,{className:`ui-tclc__name`,title:e,children:e}),t!=null&&(0,A.jsx)(`span`,{className:`ui-tclc__summary`,dir:`auto`,title:typeof t==`string`?t:void 0,children:t})]}),(0,A.jsxs)(`span`,{className:`ui-tclc__status`,children:[r===`running`&&(0,A.jsx)(R,{}),r===`success`&&(0,A.jsxs)(`svg`,{className:`ui-tclc__ok`,viewBox:`0 0 16 16`,"aria-hidden":`true`,children:[(0,A.jsx)(`circle`,{cx:`8`,cy:`8`,r:`7`}),(0,A.jsx)(`path`,{d:`M5.1 8.2 7.1 10.1 10.9 6`,pathLength:1})]}),r===`error`&&(0,A.jsx)(z,{}),(0,A.jsx)(`span`,{className:`ui-tclc__time`,children:r===`error`?`Failed`:E==null?null:U(E,r===`running`)})]},r),(0,A.jsx)(B,{})]}),(0,A.jsx)(`div`,{className:`ui-tclc__body`,id:`${g}-body`,inert:!y,children:(0,A.jsx)(`div`,{className:`ui-tclc__clip`,children:(0,A.jsxs)(`div`,{className:`ui-tclc__sections`,children:[r===`error`&&(0,A.jsxs)(`div`,{className:`ui-tclc__error`,children:[(0,A.jsx)(z,{}),(0,A.jsx)(`p`,{className:`ui-tclc__error-text`,dir:`auto`,children:o??`The tool call failed.`}),p&&(0,A.jsxs)(`button`,{type:`button`,className:`ui-tclc__retry`,onClick:p,children:[(0,A.jsxs)(`svg`,{viewBox:`0 0 16 16`,"aria-hidden":`true`,children:[(0,A.jsx)(`path`,{d:`M2.75 8a5.25 5.25 0 1 0 1.6-3.77`}),(0,A.jsx)(`path`,{d:`M2.5 2.5v2.75h2.75`})]}),`Retry`]})]}),i!==void 0&&(0,A.jsx)(I,{label:`Arguments`,value:i,cap:m}),a===void 0?r===`running`?(0,A.jsxs)(`div`,{className:`ui-tclc__section`,children:[(0,A.jsx)(`div`,{className:`ui-tclc__section-head`,children:(0,A.jsx)(`span`,{className:`ui-tclc__label`,children:`Result`})}),(0,A.jsx)(`p`,{className:`ui-tclc__pending`,children:`Waiting for result…`})]}):null:(0,A.jsx)(I,{label:`Result`,value:a,cap:m}),i===void 0&&a===void 0&&r===`success`&&(0,A.jsx)(`p`,{className:`ui-tclc__pending`,children:`No arguments or result.`})]})})})]})}function P({children:e,label:t,runningLabel:n=`Using tools…`,duration:r,defaultOpen:i=!1,open:a,onOpenChange:o,className:s}){let c=(0,k.useId)(),[l,u]=(0,k.useState)(i),d=a??l,f=k.Children.toArray(e).filter(k.isValidElement).map(e=>e.props),p=f.some(e=>e.status===`running`),m=f.filter(e=>e.status===`error`).length,h=H(p,f.reduce((e,t)=>t.status===`running`&&t.startedAt!=null&&(e==null||t.startedAt<e)?t.startedAt:e,void 0),!0),g=f.length&&f.every(e=>e.duration!=null)?f.reduce((e,t)=>e+(t.duration??0),0):null,_=p?h:r??g??h,v=`Used ${f.length.toLocaleString(`en-US`)} ${f.length===1?`tool`:`tools`}`,y=p?n:t??v,b=f.slice(-3);return(0,A.jsxs)(`div`,{className:[`ui-tclc-group`,s].filter(Boolean).join(` `),"data-running":p||void 0,"data-open":d||void 0,children:[(0,A.jsx)(`style`,{href:`ui-tool-call-clean`,precedence:`default`,children:J}),(0,A.jsx)(`span`,{className:`ui-tclc-sr`,role:`status`,"aria-live":`polite`,children:p?n:`${v}${m?`, ${m} failed`:``}`}),(0,A.jsxs)(`button`,{type:`button`,className:`ui-tclc-group__head`,"aria-expanded":d,"aria-controls":`${c}-list`,onClick:()=>{a===void 0&&u(!d),o?.(!d)},children:[(0,A.jsx)(`span`,{className:`ui-tclc-group__stack`,"aria-hidden":`true`,children:b.map((e,t)=>(0,A.jsx)(`span`,{className:`ui-tclc__icon`,children:e.icon??(0,A.jsx)(V,{})},f.length-b.length+t))}),(0,A.jsxs)(`span`,{className:`ui-tclc-group__title`,children:[(0,A.jsx)(`span`,{className:p?`ui-tclc-group__label ui-tclc__shine`:`ui-tclc-group__label`,"data-text":y,children:y}),!p&&m>0&&(0,A.jsxs)(`span`,{className:`ui-tclc-group__failed`,children:[`· `,m,` failed`]}),_!=null&&(0,A.jsxs)(`span`,{className:`ui-tclc-group__time`,children:[`· `,U(_,p)]})]},p?`busy`:`done`),(0,A.jsx)(B,{})]}),(0,A.jsx)(`div`,{className:`ui-tclc__body`,id:`${c}-list`,inert:!d,children:(0,A.jsx)(`div`,{className:`ui-tclc__clip`,children:(0,A.jsx)(`div`,{className:`ui-tclc-group__list`,children:e})})})]})}var F=640;function I({label:e,value:t,cap:n}){let{text:r,json:i}=W(t),a=(0,k.useRef)(null),[o,s]=(0,k.useState)(!1),[c,l]=(0,k.useState)(0);(0,k.useLayoutEffect)(()=>{let e=a.current,t=e?.firstElementChild;if(!e||!t)return;let n=()=>l(e.scrollHeight);n();let r=new ResizeObserver(n);return r.observe(t),()=>r.disconnect()},[r]);let u=c>n+24;return(0,A.jsxs)(`div`,{className:`ui-tclc__section`,children:[(0,A.jsxs)(`div`,{className:`ui-tclc__section-head`,children:[(0,A.jsx)(`span`,{className:`ui-tclc__label`,children:e}),(0,A.jsx)(L,{text:r,label:e.toLowerCase()})]}),(0,A.jsx)(`pre`,{ref:a,className:`ui-tclc__code`,"data-capped":u&&!o||void 0,"data-scroll":u&&o&&c>F||void 0,style:u?{maxHeight:o?Math.min(c,F):n}:void 0,children:(0,A.jsx)(`code`,{children:i?K(r):r})}),u&&(0,A.jsx)(`button`,{type:`button`,className:`ui-tclc__more`,"aria-expanded":o,onClick:()=>s(!o),children:o?`Show less`:`Show all`})]})}function L({text:e,label:t}){let[n,r]=(0,k.useState)(!1);return(0,k.useEffect)(()=>{if(!n)return;let e=window.setTimeout(()=>r(!1),1400);return()=>window.clearTimeout(e)},[n]),(0,A.jsxs)(`button`,{type:`button`,className:`ui-tclc__copy`,"data-copied":n||void 0,"aria-label":n?`Copied`:`Copy ${t}`,title:n?`Copied`:`Copy ${t}`,onClick:()=>q(e).then(e=>e&&r(!0)),children:[(0,A.jsxs)(`svg`,{className:`ui-tclc__copy-icon`,viewBox:`0 0 16 16`,"aria-hidden":`true`,children:[(0,A.jsx)(`rect`,{x:`5.5`,y:`5.5`,width:`8.5`,height:`8.5`,rx:`2`}),(0,A.jsx)(`path`,{d:`M10.5 3.75v-.25A1.5 1.5 0 0 0 9 2H3.5A1.5 1.5 0 0 0 2 3.5V9a1.5 1.5 0 0 0 1.5 1.5h.25`})]}),(0,A.jsx)(`svg`,{className:`ui-tclc__copy-done`,viewBox:`0 0 16 16`,"aria-hidden":`true`,children:(0,A.jsx)(`path`,{d:`M3.5 8.4 6.6 11.3 12.5 4.9`,pathLength:1})})]})}function R(){return(0,A.jsxs)(`svg`,{className:`ui-tclc__spinner`,viewBox:`0 0 16 16`,"aria-hidden":`true`,children:[(0,A.jsx)(`circle`,{cx:`8`,cy:`8`,r:`6`}),(0,A.jsx)(`path`,{d:`M8 2a6 6 0 0 1 6 6`})]})}function z(){return(0,A.jsxs)(`svg`,{className:`ui-tclc__err`,viewBox:`0 0 16 16`,"aria-hidden":`true`,children:[(0,A.jsx)(`circle`,{cx:`8`,cy:`8`,r:`7`}),(0,A.jsx)(`path`,{d:`M8 4.9v3.5M8 10.9v.1`})]})}function B(){return(0,A.jsx)(`svg`,{className:`ui-tclc__chevron`,viewBox:`0 0 12 12`,"aria-hidden":`true`,children:(0,A.jsx)(`path`,{d:`M3.5 5.25 6 7.75l2.5-2.5`})})}function V(){return(0,A.jsx)(`svg`,{viewBox:`0 0 16 16`,children:(0,A.jsx)(`path`,{d:`M10.2 2.4a3.5 3.5 0 0 0-4.3 4.6L2.6 10.3a1.4 1.4 0 0 0 2 2L7.9 9a3.5 3.5 0 0 0 4.6-4.3l-2 2-1.6-.4-.4-1.6 1.7-2.3Z`})})}function H(e,t,n){let r=(0,k.useRef)(null),i=(0,k.useRef)(0),[a,o]=(0,k.useState)(null);return(0,k.useEffect)(()=>{if(!e){r.current!==null&&(i.current+=Date.now()-r.current,r.current=null,o(i.current));return}n||(i.current=0),r.current=t??Date.now();let a=()=>o(i.current+Date.now()-(r.current??Date.now()));a();let s=window.setInterval(a,100);return()=>window.clearInterval(s)},[e,t,n]),a}function U(e,t){if(!t&&e<1e3)return`${Math.max(1,Math.round(e))}ms`;if(e<6e4)return`${(Math.floor(e/100)/10).toFixed(1)}s`;let n=Math.floor(e/1e3);if(n<3600)return`${Math.floor(n/60)}m ${String(n%60).padStart(2,`0`)}s`;let r=Math.floor(n/3600);return r<24?`${r}h ${String(Math.floor(n/60)%60).padStart(2,`0`)}m`:`${Math.floor(r/24)}d ${r%24}h`}function W(e){if(typeof e==`string`){let t=e.trim();if(t.startsWith(`{`)||t.startsWith(`[`))try{return{text:JSON.stringify(JSON.parse(t),null,2),json:!0}}catch{}return{text:e,json:!1}}try{let t=JSON.stringify(e,null,2);return t===void 0?{text:String(e),json:!1}:{text:t,json:!0}}catch{return{text:String(e),json:!1}}}var G=/("(?:[^"\\]|\\.)*")(\s*:)?|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;function K(e){let t=[],n=new RegExp(G.source,`g`),r=0,i;for(;i=n.exec(e);){if(i.index>r&&t.push(e.slice(r,i.index)),i[1]&&i[2])t.push((0,A.jsx)(`span`,{className:`ui-tclc__t-key`,children:i[1]},i.index),i[2]);else{let e=i[1]?`str`:/^[tfn]/.test(i[0])?`lit`:`num`;t.push((0,A.jsx)(`span`,{className:`ui-tclc__t-${e}`,children:i[0]},i.index))}r=i.index+i[0].length}return r<e.length&&t.push(e.slice(r)),t}async function q(e){try{return await navigator.clipboard.writeText(e),!0}catch{let t=document.createElement(`textarea`);t.value=e,t.style.cssText=`position:fixed;opacity:0`,document.body.appendChild(t),t.select();let n=document.execCommand(`copy`);return t.remove(),n}}var J=`
/* Colors and motion as variables – override them on .ui-tclc / .ui-tclc-group */
.ui-tclc,
.ui-tclc-group {
  --ui-tclc-card: #ffffff;
  --ui-tclc-strong: var(--aui-ink, #000000);
  --ui-tclc-ink: var(--aui-ink, rgba(0, 0, 0, 0.88));
  --ui-tclc-text: var(--aui-muted, rgba(0, 0, 0, 0.61));
  --ui-tclc-muted: var(--aui-muted, rgba(0, 0, 0, 0.45));
  --ui-tclc-faint: var(--aui-placeholder, rgba(0, 0, 0, 0.27));
  --ui-tclc-icon: var(--aui-muted, rgba(0, 0, 0, 0.447));
  --ui-tclc-line: var(--aui-border, rgba(0, 0, 0, 0.06));
  --ui-tclc-wash: var(--aui-subtle, rgba(0, 0, 0, 0.03));
  --ui-tclc-wash-big: var(--aui-subtle, rgba(0, 0, 0, 0.015));
  /* The code panel: a 2% black frame, kept opaque so the fade of capped blocks can end on it */
  --ui-tclc-code: #fafafa;
  --ui-tclc-accent: rgba(0, 96, 226, 0.765);
  --ui-tclc-red: var(--aui-red, #f04438);
  --ui-tclc-red-bg: color-mix(in srgb, var(--aui-red, #f04438) 4%, transparent);
  --ui-tclc-red-line: color-mix(in srgb, var(--aui-red, #f04438) 14%, transparent);
  --ui-tclc-key: rgba(0, 0, 0, 0.88);
  --ui-tclc-str: color-mix(in srgb, var(--aui-cyan, #14b3f0) 90%, transparent);
  --ui-tclc-num: var(--aui-warning, #b25e00);
  --ui-tclc-lit: var(--aui-purple, #a651f0);
  --ui-tclc-shine: rgba(255, 255, 255, 0.82);
  /* Strokes are shadows: a 0.5px hairline plus a soft lift */
  --ui-tclc-shadow: 0 0 0 0.5px rgba(0, 0, 0, 0.06), 0 1px 1px -1px rgba(0, 0, 0, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.05);
  --ui-tclc-focus: var(--aui-focus, rgba(0, 96, 226, 0.7));
  --ui-tclc-ease: var(--aui-ease, cubic-bezier(0.22, 1, 0.36, 1));
  --ui-tclc-mono: var(--aui-font-mono, ui-monospace, "SF Mono", Menlo, monospace);
  box-sizing: border-box;
  container-type: inline-size;
  min-width: 0;
  color: var(--ui-tclc-ink);
  font-family: var(--aui-font, "Inter", "InterVariable", ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif);
  font-size: 13px;
  line-height: 20px;
  font-weight: 400;
  -webkit-font-smoothing: antialiased;
}
.ui-tclc *,
.ui-tclc-group * { box-sizing: border-box; }

.ui-tclc {
  position: relative;
  border-radius: var(--aui-radius-lg, 10px);
  background: var(--aui-surface, var(--ui-tclc-card));
  box-shadow: var(--aui-shadow-card, var(--ui-tclc-shadow));
}
.ui-tclc-sr {
  position: absolute;
  width: 1px;
  height: 1px;
  overflow: hidden;
  clip-path: inset(50%);
  white-space: nowrap;
}

/* Header row: icon, name + summary, status, chevron – everything truncates before it overflows */
.ui-tclc__head {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  gap: 10px;
  width: 100%;
  min-height: 44px;
  padding: 0 14px;
  border-radius: var(--aui-radius-lg, 10px);
  cursor: pointer;
  transition: background-color 160ms ease, border-radius 0ms linear 380ms;
}
.ui-tclc[data-open] .ui-tclc__head {
  border-radius: var(--aui-radius-lg, 10px) var(--aui-radius-lg, 10px) 0 0;
  transition: background-color 160ms ease;
}
.ui-tclc__head:focus-visible,
.ui-tclc-group__head:focus-visible,
.ui-tclc__copy:focus-visible,
.ui-tclc__more:focus-visible,
.ui-tclc__retry:focus-visible {
  outline: 2px solid var(--ui-tclc-focus);
  outline-offset: 2px;
}
@media (hover: hover) {
  .ui-tclc__head:hover { background: var(--ui-tclc-wash-big); }
  .ui-tclc__head:hover .ui-tclc__chevron { stroke: var(--ui-tclc-ink); }
  .ui-tclc-group__head:hover { background: var(--ui-tclc-wash); color: var(--ui-tclc-ink); }
  .ui-tclc__copy:hover { background: var(--ui-tclc-wash-big); color: var(--ui-tclc-ink); }
  .ui-tclc__more:hover { color: var(--ui-tclc-ink); }
  .ui-tclc__retry:hover { background: var(--ui-tclc-wash-big); }
}

/* The tool's icon: a plain 16px glyph, no tile */
.ui-tclc__icon {
  display: grid;
  place-items: center;
  flex: none;
  width: 16px;
  height: 16px;
  color: var(--ui-tclc-icon);
}
.ui-tclc__icon > svg { width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.4; stroke-linecap: round; stroke-linejoin: round; }

.ui-tclc__main {
  display: flex;
  align-items: baseline;
  gap: 8px;
  flex: 1;
  min-width: 0;
}
.ui-tclc__name {
  flex: 0 1 auto;
  max-width: 55%;
  overflow: hidden;
  color: var(--ui-tclc-strong);
  font-family: var(--ui-tclc-mono);
  font-size: 12px;
  font-weight: 500;
  letter-spacing: 0;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.ui-tclc__summary {
  flex: 1 1 0;
  min-width: 0;
  overflow: hidden;
  color: var(--ui-tclc-text);
  text-overflow: ellipsis;
  white-space: nowrap;
}

.ui-tclc__status {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex: none;
  color: var(--ui-tclc-muted);
  font-size: 12px;
  line-height: 16px;
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
  animation: ui-tclc-in 360ms var(--ui-tclc-ease) backwards;
}
.ui-tclc[data-status="error"] .ui-tclc__status { color: var(--ui-tclc-red); font-weight: 500; }
.ui-tclc__status > svg { width: 14px; height: 14px; flex: none; fill: none; stroke-linecap: round; stroke-linejoin: round; }
.ui-tclc__spinner circle { stroke: var(--ui-tclc-line); stroke-width: 1.6; }
.ui-tclc__spinner path { stroke: var(--ui-tclc-accent); stroke-width: 1.6; }
.ui-tclc__spinner { animation: ui-tclc-spin 800ms linear infinite; }
/* Done: a solid blue dot whose white check draws itself */
.ui-tclc__ok { animation: ui-tclc-pop 460ms cubic-bezier(0.34, 1.56, 0.64, 1) both; }
.ui-tclc__ok circle { fill: var(--ui-tclc-accent); }
.ui-tclc__ok path { stroke: #fff; stroke-width: 1.5; stroke-dasharray: 1; stroke-dashoffset: 1; animation: ui-tclc-draw 360ms var(--ui-tclc-ease) 160ms forwards; }
.ui-tclc__err circle { fill: var(--ui-tclc-red); }
.ui-tclc__err path { stroke: #fff; stroke-width: 1.6; stroke-linecap: round; }

.ui-tclc__chevron {
  flex: none;
  width: 12px;
  height: 12px;
  fill: none;
  stroke: var(--ui-tclc-icon);
  stroke-width: 1.2;
  stroke-linecap: round;
  stroke-linejoin: round;
  transition: transform 360ms var(--ui-tclc-ease), stroke 160ms ease;
}
.ui-tclc[data-open] > .ui-tclc__head .ui-tclc__chevron,
.ui-tclc-group[data-open] > .ui-tclc-group__head .ui-tclc__chevron { transform: rotate(180deg); }

/* Body: grows from 0fr to 1fr, so the height animates without measuring */
.ui-tclc__body {
  display: grid;
  grid-template-rows: 0fr;
  opacity: 0;
  transition: grid-template-rows 380ms var(--ui-tclc-ease), opacity 240ms ease;
}
.ui-tclc[data-open] > .ui-tclc__body,
.ui-tclc-group[data-open] > .ui-tclc__body {
  grid-template-rows: 1fr;
  opacity: 1;
}
.ui-tclc__clip { min-height: 0; overflow: hidden; }
.ui-tclc__sections {
  display: grid;
  gap: 14px;
  padding: 12px 14px 14px;
  border-top: 0.5px solid var(--ui-tclc-line);
}

.ui-tclc__section { display: grid; gap: 6px; min-width: 0; }
.ui-tclc__section-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  min-height: 28px;
}
/* Tiny uppercase labels: "ARGUMENTS", "RESULT" */
.ui-tclc__label {
  color: var(--ui-tclc-muted);
  font-size: 10px;
  line-height: 16px;
  font-weight: 500;
  letter-spacing: 0.5px;
  text-transform: uppercase;
}
.ui-tclc__pending { margin: 0; color: var(--ui-tclc-muted); font-size: 12px; line-height: 16px; }

/* Copy: a small white icon button with the card's hairline */
.ui-tclc__copy {
  all: unset;
  position: relative;
  display: grid;
  place-items: center;
  width: 28px;
  height: 28px;
  border-radius: calc(var(--aui-radius-sm, 5px) + 1px);
  background: var(--aui-surface, var(--ui-tclc-card));
  box-shadow: var(--ui-tclc-shadow);
  color: var(--ui-tclc-icon);
  cursor: pointer;
  transition: background-color 160ms ease, color 160ms ease;
}
.ui-tclc__copy svg {
  position: absolute;
  width: 16px;
  height: 16px;
  fill: none;
  stroke: currentColor;
  stroke-width: 1.4;
  stroke-linecap: round;
  stroke-linejoin: round;
  transition: opacity 200ms ease, transform 320ms var(--ui-tclc-ease), filter 200ms ease;
}
.ui-tclc__copy-icon rect { fill: currentColor; stroke: none; }
.ui-tclc__copy-done { opacity: 0; transform: scale(0.6); filter: blur(2px); stroke-width: 1.7; }
.ui-tclc__copy[data-copied] { color: var(--ui-tclc-accent); }
.ui-tclc__copy[data-copied] .ui-tclc__copy-icon { opacity: 0; transform: scale(0.6); filter: blur(2px); }
.ui-tclc__copy[data-copied] .ui-tclc__copy-done { opacity: 1; transform: none; filter: none; }

/* Code: a faint panel with a 0.5px frame; wraps instead of scrolling sideways, capped blocks fade out */
.ui-tclc__code {
  position: relative;
  margin: 0;
  padding: 10px 12px;
  overflow: hidden;
  border-radius: calc(var(--aui-radius-sm, 5px) + 3px);
  background: var(--ui-tclc-code);
  box-shadow: inset 0 0 0 0.5px var(--ui-tclc-line);
  color: var(--ui-tclc-muted);
  font-family: var(--ui-tclc-mono);
  font-size: 12px;
  line-height: 20px;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  tab-size: 2;
  transition: max-height 420ms var(--ui-tclc-ease);
}
.ui-tclc__code code { display: block; font: inherit; }
.ui-tclc__code::after {
  content: "";
  position: absolute;
  left: 0.5px;
  right: 0.5px;
  bottom: 0.5px;
  height: 56px;
  border-radius: 0 0 calc(var(--aui-radius-sm, 5px) + 2.5px) calc(var(--aui-radius-sm, 5px) + 2.5px);
  background: linear-gradient(to bottom, transparent, var(--ui-tclc-code));
  opacity: 0;
  transition: opacity 240ms ease;
  pointer-events: none;
}
.ui-tclc__code[data-capped]::after { opacity: 1; }
.ui-tclc__code[data-scroll] { overflow-y: auto; overscroll-behavior: contain; }
.ui-tclc__t-key { color: var(--ui-tclc-key); }
.ui-tclc__t-str { color: var(--ui-tclc-str); }
.ui-tclc__t-num { color: var(--ui-tclc-num); }
.ui-tclc__t-lit { color: var(--ui-tclc-lit); }

.ui-tclc__more {
  all: unset;
  justify-self: start;
  padding: 2px 4px;
  margin-left: -4px;
  border-radius: 6px;
  color: var(--ui-tclc-text);
  font-size: 12px;
  line-height: 16px;
  font-weight: 500;
  cursor: pointer;
  transition: color 160ms ease;
}

/* Error: the message on a faint red panel and an optional white Retry button */
.ui-tclc__error {
  display: flex;
  align-items: center;
  gap: 8px;
  min-height: 44px;
  padding: 8px 8px 8px 12px;
  border-radius: calc(var(--aui-radius-sm, 5px) + 3px);
  background: var(--ui-tclc-red-bg);
  box-shadow: inset 0 0 0 0.5px var(--ui-tclc-red-line);
}
.ui-tclc__error > .ui-tclc__err { flex: none; align-self: flex-start; width: 16px; height: 16px; margin-top: 6px; }
.ui-tclc__error-text {
  flex: 1;
  min-width: 0;
  /* A stack trace stops at 10 lines and scrolls, so Retry and the arguments stay close */
  max-height: 200px;
  margin: 0;
  overflow-y: auto;
  overscroll-behavior: contain;
  white-space: pre-line;
  color: var(--ui-tclc-red);
  font-size: 13px;
  line-height: 20px;
  overflow-wrap: anywhere;
}
.ui-tclc__retry {
  all: unset;
  box-sizing: border-box;
  display: inline-flex;
  align-items: center;
  gap: 6px;
  flex: none;
  height: 28px;
  padding: 0 10px 0 6px;
  border-radius: calc(var(--aui-radius-sm, 5px) + 1px);
  background: var(--aui-surface, var(--ui-tclc-card));
  box-shadow: var(--ui-tclc-shadow);
  color: var(--ui-tclc-strong);
  font-size: 13px;
  line-height: 20px;
  font-weight: 500;
  cursor: pointer;
  transition: background-color 160ms ease;
}
.ui-tclc__retry svg { width: 16px; height: 16px; fill: none; stroke: var(--ui-tclc-icon); stroke-width: 1.5; stroke-linecap: round; stroke-linejoin: round; }
.ui-tclc__retry:active svg { transform: rotate(-60deg); transition: transform 200ms var(--ui-tclc-ease); }

/* Group: one quiet line with the tool icons stacked on small white tiles, the cards below */
.ui-tclc-group { display: grid; }
.ui-tclc-group__head {
  all: unset;
  box-sizing: border-box;
  display: flex;
  align-items: center;
  gap: 8px;
  justify-self: start;
  max-width: 100%;
  min-height: 32px;
  margin-left: -6px;
  padding: 4px 10px 4px 6px;
  border-radius: calc(var(--aui-radius, 7px) + 1px);
  color: var(--ui-tclc-ink);
  cursor: pointer;
  transition: background-color 160ms ease, color 160ms ease;
}
.ui-tclc-group__stack { display: flex; flex: none; padding: 0.5px; }
.ui-tclc-group__stack .ui-tclc__icon {
  width: 22px;
  height: 22px;
  border-radius: 6px;
  background: var(--ui-tclc-card);
  box-shadow: var(--ui-tclc-shadow);
  animation: ui-tclc-pop 420ms var(--ui-tclc-ease) both;
}
.ui-tclc-group__stack .ui-tclc__icon + .ui-tclc__icon { margin-left: -4px; }
.ui-tclc-group__stack .ui-tclc__icon > svg { width: 12px; height: 12px; stroke-width: 1.5; }
.ui-tclc-group__title {
  display: flex;
  align-items: baseline;
  gap: 6px;
  min-width: 0;
  white-space: nowrap;
  animation: ui-tclc-in 360ms var(--ui-tclc-ease) backwards;
}
.ui-tclc-group__label {
  position: relative;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  color: inherit;
  font-weight: 500;
}
.ui-tclc-group__label.ui-tclc__shine { color: var(--ui-tclc-muted); }
.ui-tclc-group__failed { flex: none; color: var(--ui-tclc-red); }
.ui-tclc-group__time { flex: none; color: var(--ui-tclc-faint); font-variant-numeric: tabular-nums; }
.ui-tclc-group__list { display: grid; gap: 8px; padding: 6px 0 2px; }

/* A soft light sweeping over "Using tools…" */
.ui-tclc__shine::after {
  content: attr(data-text);
  content: attr(data-text) / "";
  position: absolute;
  inset: 0;
  white-space: nowrap;
  color: transparent;
  background: linear-gradient(90deg, transparent 38%, var(--ui-tclc-shine) 50%, transparent 62%) 100% 0 / 300% 100% no-repeat;
  -webkit-background-clip: text;
  background-clip: text;
  animation: ui-tclc-sweep 1.8s linear infinite;
  pointer-events: none;
}

@keyframes ui-tclc-in {
  from { opacity: 0; transform: translateY(3px); filter: blur(2px); }
  to { opacity: 1; transform: none; filter: none; }
}
@keyframes ui-tclc-pop {
  from { opacity: 0; transform: scale(0.6); }
  to { opacity: 1; transform: none; }
}
@keyframes ui-tclc-spin { to { transform: rotate(360deg); } }
@keyframes ui-tclc-draw { to { stroke-dashoffset: 0; } }
@keyframes ui-tclc-sweep {
  from { background-position: 100% 0; }
  to { background-position: 0% 0; }
}

/* Narrow (phones): a little less padding, the summary gives way first */
@container (max-width: 360px) {
  .ui-tclc__head { gap: 8px; padding: 0 12px; }
  .ui-tclc__sections { padding: 12px 12px 12px; }
}
/* Touch screens: bigger tap targets */
@media (pointer: coarse) {
  .ui-tclc__head { min-height: 52px; }
}
@media (prefers-reduced-motion: reduce) {
  .ui-tclc *,
  .ui-tclc-group *,
  .ui-tclc *::after,
  .ui-tclc-group *::after {
    animation-duration: 1ms !important;
    animation-delay: 0ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 1ms !important;
  }
  .ui-tclc__shine::after { display: none; }
  .ui-tclc__ok path { stroke-dashoffset: 0; }
}

/* Dark mode: follows a .dark class or data-theme="dark" on any ancestor, e.g. <html> */
:where(.dark, [data-theme="dark"]) .ui-tclc,
:where(.dark, [data-theme="dark"]) .ui-tclc-group {
  --ui-tclc-card: #1c1c1e;
  --ui-tclc-strong: var(--aui-ink, #ffffff);
  --ui-tclc-ink: var(--aui-ink, rgba(255, 255, 255, 0.9));
  --ui-tclc-text: var(--aui-muted, rgba(255, 255, 255, 0.62));
  --ui-tclc-muted: var(--aui-muted, rgba(255, 255, 255, 0.46));
  --ui-tclc-faint: var(--aui-placeholder, rgba(255, 255, 255, 0.3));
  --ui-tclc-icon: var(--aui-muted, rgba(255, 255, 255, 0.5));
  --ui-tclc-line: var(--aui-border, rgba(255, 255, 255, 0.08));
  --ui-tclc-wash: var(--aui-subtle, rgba(255, 255, 255, 0.04));
  --ui-tclc-wash-big: var(--aui-subtle, rgba(255, 255, 255, 0.025));
  --ui-tclc-code: #212123;
  --ui-tclc-accent: var(--aui-blue, #4fb0fe);
  --ui-tclc-red: var(--aui-danger, #ff8a7a);
  --ui-tclc-red-bg: color-mix(in srgb, var(--aui-red, #ff6b5f) 7%, transparent);
  --ui-tclc-red-line: color-mix(in srgb, var(--aui-red, #ff6b5f) 18%, transparent);
  --ui-tclc-key: rgba(255, 255, 255, 0.9);
  --ui-tclc-str: var(--aui-cyan, #5cc6ee);
  --ui-tclc-num: var(--aui-orange, #f2a15c);
  --ui-tclc-lit: #cfaff5;
  --ui-tclc-shine: #ffffff;
  --ui-tclc-shadow: 0 0 0 0.5px rgba(255, 255, 255, 0.1), 0 1px 2px 0 rgba(0, 0, 0, 0.4);
  --ui-tclc-focus: var(--aui-focus, rgba(77, 141, 255, 0.8));
}
`,Y=[{q:`What must I never do?`},{q:`Which database do we use?`},{q:`How do I deploy?`},{q:`What did we decide about tests?`}],X=[{q:`What database does shop use now?`,project:`shop`},{q:`What must I never do?`},{q:`How do I release memoripy?`,project:`memoripy`},{q:`Which model writes chatterbox replies?`,project:`chatterbox`}];function Z(e){return[{q:`What does ChatGPT say about ${e}'s pricing?`},{q:`Is ${e} available in the UAE?`},{q:`What do engines get wrong about ${e}?`},{q:`What is ${e}?`}]}function Q({params:e,projects:t}){let n=T(),r=e.get(`q`)??``,i=e.get(`project`),[o,s]=(0,k.useState)(r),[l,u]=(0,k.useState)(i??`all`),[d,f]=(0,k.useState)(r?{q:r,project:i,n:0}:null),[p,m]=(0,k.useState)(null),[h,_]=(0,k.useState)(null),[x,S]=(0,k.useState)(!1);(0,k.useEffect)(()=>{if(!d)return;let e=new AbortController;return S(!0),_(null),a.recall(d.q,d.project,e.signal).then(e=>{m(e),S(!1)}).catch(e=>{e.name!==`AbortError`&&(_(e),S(!1))}),()=>e.abort()},[d]);let j=(e,t)=>{let n=e.trim();if(!n)return;let r=t===`all`?null:t;f(e=>({q:n,project:r,n:(e?.n??0)+1})),C(`recall`,{q:n,project:r},!0)};return(0,A.jsxs)(`div`,{className:`page page--recall`,children:[(0,A.jsx)(y,{title:`Recall`,description:n.aeo?`Ask what engines say about ${n.brand}. Memoripy finds the facts and claims that apply, says why each was picked, and builds a small pack instead of every raw answer.`:`Ask what an agent would get. Memoripy finds the memories that apply, says why each one was picked, and builds the small pack the agent receives instead of the whole history.`}),(0,A.jsxs)(`form`,{className:`recall-form`,role:`search`,onSubmit:e=>{e.preventDefault(),j(o,l)},children:[(0,A.jsxs)(`div`,{className:`recall-form__row`,children:[(0,A.jsx)(D,{size:`lg`,className:`recall-form__field`,"aria-label":`Question`,placeholder:n.recallPlaceholder,prefix:(0,A.jsx)(g,{}),value:o,onChange:e=>s(e.target.value),clearable:!0,autoFocus:!r}),(0,A.jsx)(w,{type:`submit`,size:`lg`,loading:x,disabled:!o.trim(),children:`Recall`})]}),(0,A.jsxs)(`div`,{className:`recall-form__row recall-form__row--opts`,children:[(0,A.jsx)(`span`,{className:`recall-form__label`,"aria-hidden":`true`,children:n.aeo?`In`:`As if working in`}),(0,A.jsx)(E,{projects:t,ariaLabel:n.aeo?`Campaign`:`As if working in project`,allLabel:n.anyProject,value:l,onChange:e=>{u(e),d&&j(o||d.q,e)}})]}),(0,A.jsx)(`div`,{className:`suggest`,"aria-label":`Try one`,children:(n.aeo?Z(n.brand):c()?X:Y).map(e=>(0,A.jsx)(`button`,{type:`button`,className:`suggest__chip`,onClick:()=>{s(e.q);let n=e.project&&t.some(t=>t.id===e.project)?e.project:`all`;u(n),j(e.q,n)},children:e.q},e.q))})]}),h?(0,A.jsx)(v,{error:h,onRetry:()=>d&&f({...d,n:d.n+1})}):x&&!p?(0,A.jsx)(`div`,{className:`recall-wait`,children:(0,A.jsx)(O,{phases:[`Searching memory`,`Ranking by lane`,`Building the pack`],interval:320})}):p?(0,A.jsx)($,{result:p,loading:x,projectNames:Object.fromEntries(t.map(e=>[e.id,e.name]))}):(0,A.jsx)(b,{icon:(0,A.jsx)(g,{}),title:n.aeo?`Ask what engines say about ${n.brand}`:`Ask a question your agent would ask`,text:n.aeo?`Recall searches your campaigns' facts and every engine's claims, and shows the exact pack it would hand over.`:`Recall runs the same search an agent runs at the start of a session, so you can see exactly what it would be told.`})]})}function $({result:t,loading:i,projectNames:a}){let c=T(),u=e=>c.aeo?e===1?`fact or claim`:`facts and claims`:e===1?`memory`:`memories`,p=Math.max(1,...t.lanes.map(e=>e.hits));return(0,A.jsxs)(`div`,{className:`recall-results`,"data-loading":i||void 0,"aria-busy":i,children:[(0,A.jsxs)(`div`,{className:`recall-results__main`,children:[(0,A.jsxs)(`div`,{className:`recall-summary`,children:[(0,A.jsxs)(`p`,{className:`recall-summary__line`,children:[t.abstained?`Not enough evidence`:`${t.items.length} ${u(t.items.length)} recalled`,(0,A.jsxs)(`span`,{className:`muted`,children:[` · `,e(t.timing_ms),` ms`]})]}),(0,A.jsx)(`ul`,{className:`lanes`,"aria-label":`Retrieval lanes`,children:t.lanes.map(e=>(0,A.jsxs)(`li`,{className:`lanes__row`,"data-zero":e.hits===0||void 0,children:[(0,A.jsx)(`span`,{className:`lanes__name`,children:f(e.lane,l)}),(0,A.jsx)(`span`,{className:`lanes__track`,"aria-hidden":`true`,children:(0,A.jsx)(`span`,{className:`lanes__bar`,style:{width:`${e.hits/p*100}%`}})}),(0,A.jsx)(`span`,{className:`lanes__num`,children:e.hits})]},e.lane))})]}),t.abstained&&(0,A.jsxs)(`div`,{className:`abstain`,role:`status`,children:[(0,A.jsx)(m,{}),(0,A.jsxs)(`div`,{children:[(0,A.jsx)(`p`,{className:`abstain__title`,children:`Memoripy won't guess here`}),(0,A.jsx)(`p`,{className:`abstain__text`,children:`No stored memory supports an answer. The pack tells the agent to ask you instead of making something up.`})]})]}),t.items.length>0&&(0,A.jsx)(P,{label:`Recalled ${t.items.length} ${u(t.items.length)}`,duration:t.timing_ms,defaultOpen:!0,children:t.items.map((e,t)=>(0,A.jsx)(N,{name:c.aeo?e.action?`action · ${e.action.status}`:d(e)?`truth`:`${(e.speaker??n(e.app)).toLowerCase()} · ${e.verdict??`no verdict`}`:s[e.kind].toLowerCase(),summary:e.statement,status:`success`,icon:c.aeo?d(e)?(0,A.jsx)(_,{size:14}):(0,A.jsx)(h,{verdict:e.verdict,size:14}):(0,A.jsx)(te,{kind:e.kind}),defaultOpen:t===0,args:{found_by:e.found_by.join(`, `),tier:e.tier,score:Number(e.score.toPrecision(3)),[c.aeo?`campaign`:`applies_to`]:e.project_ids.length?e.project_ids.map(e=>a[e]??e).join(`, `):c.aeo?`none`:`everywhere`},result:ee(e),maxCodeHeight:260},e.memory_id))},t.query)]}),(0,A.jsxs)(`div`,{className:`recall-results__side`,children:[(0,A.jsx)(r,{children:(0,A.jsx)(j,{pack:t.pack.tokens,baseline:t.baseline.tokens,baselineLabel:t.baseline.label,eyebrow:c.aeo?`The pack, compared with the raw answers`:void 0,rawNoun:c.aeo?`raw answers`:void 0})}),(0,A.jsxs)(r,{className:`pack-card`,children:[(0,A.jsx)(S,{titleAs:`h2`,title:c.aeo?`The pack`:`What the agent receives`,description:c.aeo?`This exact text is what Memoripy hands over, with ids it can cite.`:`This exact text goes into the agent's context, with ids it can cite.`}),(0,A.jsx)(o,{code:t.pack.markdown,filename:`context-pack.md`,language:`md`,wrap:!0,maxHeight:440})]})]})]})}function ee(e){let t=[`Why: ${e.why}`];return e.evidence.slice(0,2).forEach(r=>{let a=e.speaker?e.speaker:r.speaker===`assistant`?`Assistant`:r.speaker&&r.speaker!==`owner`&&r.speaker!==`you`?r.speaker:`You`,o=[r.app&&!e.speaker?n(r.app):null,i(r.occurred_at)].filter(Boolean).join(`, `),s=r.span?r.excerpt.slice(r.span[0],r.span[1]):r.excerpt;t.push(``,`${a} (${o}):`,`“${s}”`)}),t.join(`
`)}function te({kind:e}){let t=p(e);return(0,A.jsx)(`svg`,{width:`16`,height:`16`,viewBox:`-8 -8 16 16`,"aria-hidden":`true`,children:e===`constraint`?(0,A.jsx)(`rect`,{x:-4.2,y:-4.2,width:8.4,height:8.4,rx:1.2,transform:`rotate(45)`,style:{fill:t}}):e===`decision`?(0,A.jsx)(`rect`,{x:-5,y:-5,width:10,height:10,rx:2.6,style:{fill:t}}):(0,A.jsx)(`circle`,{r:5.2,style:{fill:t}})})}export{Q as RecallScreen};