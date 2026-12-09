const a=globalThis.__cguNativeAsset;
if (!a || a.token!==r.token || a.conversation!==r.conversation || a.user!==r.user || location.origin!=='https://chatgpt.com' || !location.pathname.endsWith('/c/'+r.conversation)) return JSON.stringify({ok:false});
if (!Number.isSafeInteger(r.start) || !Number.isSafeInteger(r.end) || r.start<0 || r.end<=r.start || r.end>a.data.length || r.end-r.start>192*1024) return JSON.stringify({ok:false});
const b=a.data.subarray(r.start,r.end);
let s='';
for(let i=0;i<b.length;i+=8192) s+=String.fromCharCode(...b.subarray(i,i+8192));
return JSON.stringify({ok:true,offset:r.start,b64:btoa(s)});
