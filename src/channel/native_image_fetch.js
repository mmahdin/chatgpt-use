// req is injected as JSON by Rust. No URL or model-controlled script is used.
try {
  if (location.origin !== 'https://chatgpt.com' || !location.pathname.endsWith('/c/'+req.conversation)) throw Error('conversation changed');
  const now=__cguNativeImages();
  if (now.user_id!==req.user || now.pending!==0 || (now.assets.length!==req.assets.length || now.assets.some((a,i)=>a.key!==req.assets[i].key || a.width!==req.assets[i].width || a.height!==req.assets[i].height))) throw Error('image turn changed');
  const img=now.nodes[req.index];
  if (!img) throw Error('image disappeared');
  const url=new URL(img.currentSrc || img.src);
  if (url.username || url.password) throw Error("unexpected image source credentials");
  const blob=url.protocol==='blob:' && url.origin===location.origin;
  const own=url.protocol==='https:' && url.origin===location.origin && /\/(estuary\/content|files\/download)(\/|$)/.test(url.pathname);
  const cdn=url.protocol==='https:' && (url.hostname==='oaiusercontent.com' || url.hostname.endsWith('.oaiusercontent.com'));
  if (!blob && !own && !cdn) throw Error('unrecognized image source');
  const abort=new AbortController();
  const timer=setTimeout(()=>abort.abort(),20000);
  let data;
  try {
    const response=await fetch(url.href,{credentials:own?'same-origin':'omit',redirect:'error',signal:abort.signal});
    if (!response.ok || !response.body) throw Error('image source not available');
    const reader=response.body.getReader(), chunks=[];
    let size=0;
    for (;;) {
      const {done,value}=await reader.read();
      if (done) break;
      size+=value.length;
      if (size>req.maxBytes) {await reader.cancel();throw Error('image too large');}
      chunks.push(value);
    }
    if (!size) throw Error('empty image');
    data=new Uint8Array(size);
    let offset=0;
    for (const chunk of chunks) {data.set(chunk,offset);offset+=chunk.length;}
  } finally {clearTimeout(timer);}
  const digest=await crypto.subtle.digest('SHA-256',data);
  const sha256=[...new Uint8Array(digest)].map(n=>n.toString(16).padStart(2,'0')).join('');
  globalThis.__cguNativeAsset={token:req.token,conversation:req.conversation,user:req.user,data};
  return JSON.stringify({ok:true,bytes:data.length,sha256});
} catch(e) {return JSON.stringify({ok:false,error:String(e.message||'image fetch failed')});}
