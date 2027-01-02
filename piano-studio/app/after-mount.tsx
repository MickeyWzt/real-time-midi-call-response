'use client';

import {useEffect} from 'react';

// Both widgets move or update DOM nodes. Mount after hydration so React
// cannot replace a live choice with its initial server-rendered markup.
export function AfterMount({src}:{src:'/assets/home-setup.js'|'/analytics-options.js'}){
  useEffect(()=>{
    const script=document.createElement('script');
    script.type='module';
    script.src=src;
    document.body.appendChild(script);
    return ()=>{script.remove();};
  },[src]);
  return null;
}
