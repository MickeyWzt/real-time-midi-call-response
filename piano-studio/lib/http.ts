export const headers={'Cache-Control':'private, no-store, max-age=0','Vary':'Cookie','X-Content-Type-Options':'nosniff','Cross-Origin-Resource-Policy':'same-origin','Referrer-Policy':'no-referrer'};
export const json=(body:unknown,status=200)=>Response.json(body,{headers,status});
export const fail=(message:string,status=400)=>json({error:message},status);
export async function read(req:Request,limit:number) {
  if(Number(req.headers.get('content-length'))>limit)throw new RangeError();
  const reader=req.body?.getReader();
  if(!reader)throw new SyntaxError();
  const decoder=new TextDecoder('utf-8',{fatal:true});
  let str='',size=0;
  while(true){
    const {done,value}=await reader.read();if(done) break;
    size+=value.byteLength;
    if(size>limit){await reader.cancel();throw new RangeError();}
    str+=decoder.decode(value,{stream:true});
  }
  return JSON.parse(str+decoder.decode());
}
