// Copyright (c) 2026 The Gravel Engine contributors
// MIT licence.
//
// The images of the reader: before they are sent, in the conversation, and enlarged. They come from the reader only. Images that the model writes
// about stay links.

import {createContext, memo, useContext, useEffect, useState} from "react";

import {IMAGE_TYPES} from "./images.ts";
import {Dialog, DialogHead, Icon, IconButton} from "./parts.tsx";
import type {Attachment, Session} from "./session.ts";
import type {ImageStore} from "./store.ts";
import type {ImageInfo} from "./types.ts";

const number = (value: number) => value.toLocaleString("en");
const sizeOf = (width: number, height: number) => `${number(width)} × ${number(height)}`;
const bytesOf = (bytes: number) => (bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1000))} kB` : `${(bytes / 1e6).toFixed(1)} MB`);
const nameOf = (image: ImageInfo) => `Image, ${sizeOf(image.width, image.height)} pixels`;

/** What a reader may want to know about an image. */
const factsOf = (image: ImageInfo) => [`${sizeOf(image.width, image.height)} pixels, ${bytesOf(image.bytes)}, ${number(image.tokens)} tokens`,
  image.from && `shrunk from ${sizeOf(...image.from)}`, image.firstFrame && "only the first picture of the GIF"].filter(Boolean).join(", ");

// The address of an image for as long as it is shown. Null while it loads, and false if it is gone.
function useImage(store: ImageStore, id: string): string | null | false {
  const [address, setAddress] = useState<string | null | false>(null);
  useEffect(() => {
    let url: string | null = null, left = false;
    void store.get(id).then((blob) => {
      if (left) return;
      url = blob && URL.createObjectURL(blob);
      setAddress(url ?? false);
    });
    return () => { left = true; if (url) URL.revokeObjectURL(url); };
  }, [store, id]);
  return address;
}

export function Picture({store, image, className}: {store: ImageStore; image: ImageInfo; className: string}) {
  const address = useImage(store, image.id);
  if (address === false) return <span className={`${className} gone`}><Icon name="image"/>No longer in this browser</span>;
  return <img className={className} src={address ?? undefined} alt={nameOf(image)} width={image.width} height={image.height} decoding="async"/>;
}

/** Enlarges an image. */
export const Enlarge = createContext<(image: ImageInfo) => void>(() => {});

/** The images of a question in the conversation. */
export const Pictures = memo(({store, images}: {store: ImageStore; images: ImageInfo[]}) => {
  const enlarge = useContext(Enlarge);
  return (
    <div className={`pictures ${images.length > 1 ? "several" : ""}`}>{images.map((image, index) => (
      <button type="button" key={index} title={`Enlarge. ${factsOf(image)}`} aria-label={`Enlarge the image, ${sizeOf(image.width, image.height)} pixels`} onClick={() => enlarge(image)}>
        <Picture store={store} image={image} className="picture"/></button>))}</div>
  );
});

export function Viewer({store, image, onClose}: {store: ImageStore; image: ImageInfo | null; onClose: () => void}) {
  return (
    <Dialog id="viewer" title="Image" open={!!image} onClose={onClose}>
      {image && <form method="dialog"><DialogHead title="Image"/><Picture store={store} image={image} className="large"/><p className="note">{factsOf(image)}</p></form>}
    </Dialog>
  );
}

function AttachmentView({attachment, session}: {attachment: Attachment; session: Session}) {
  const {key, image, isWorking, original, canSwitch} = attachment;
  // Only if it makes a difference, or was asked for.
  const switches = canSwitch && (original || !!image?.from);
  return (
    <li className="attachment" aria-busy={isWorking}>
      {image ? <Picture store={session.images} image={image} className="thumb"/> : <span className="thumb"/>}
      <div className="attachment-facts">
        {isWorking || !image ? <span>Preparing</span> : <>
          <span>{sizeOf(image.width, image.height)}</span>
          <span className="note">{image.from ? `shrunk from ${sizeOf(...image.from)}` : image.firstFrame ? "first picture of the GIF" : bytesOf(image.bytes)}</span>
          <span className="note">{number(image.tokens)} tokens</span></>}
        {switches && <label className="check" title="For small text. It takes more of the context and more time, in which nobody else gets an answer">
          <input type="checkbox" checked={original} disabled={isWorking} onChange={() => session.switchSize(key)}/> Original size</label>}
      </div>
      <IconButton icon="close" title="Remove the image" onClick={() => session.detach(key)}/>
    </li>
  );
}

/** The images that go with the next question, and why something could not. */
export function Attachments({attachments, problem, session}: {attachments: Attachment[]; problem: string | null; session: Session}) {
  return (
    <>
      {attachments.length > 0 && <ul id="attachments" aria-label="Images of the next question">{attachments.map((attachment) => (
        <AttachmentView key={attachment.key} attachment={attachment} session={session}/>))}</ul>}
      {problem && <p id="attach-problem" className="problem" role="alert">{problem}</p>}
    </>
  );
}

/** The button that opens the system's choice of files, which has the camera on a phone. Safari makes JPEGs of HEIC photos, because it is asked for JPEG. */
export function AttachButton({session}: {session: Session}) {
  return (
    <label className="icon-button" id="attach-button" title="Attach images. You can also paste them or drop them here"><Icon name="image"/>
      <input type="file" id="files" aria-label="Attach images" accept={IMAGE_TYPES.join()} multiple onChange={({currentTarget: field}) => {
        session.attach([...field.files ?? []]);
        // So that the same file can be chosen again.
        field.value = "";
      }}/></label>
  );
}

const hasFiles = (event: DragEvent) => !!event.dataTransfer?.types.includes("Files");

/** Takes files that are dropped anywhere on the page. Without this, the browser would leave the page and open them. `onFiles` is null where they are of no use. */
export function useDrop(onFiles: ((files: File[]) => void) | null): boolean {
  const [over, setOver] = useState(false);
  useEffect(() => {
    const onOver = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      event.dataTransfer!.dropEffect = onFiles ? "copy" : "none";
      setOver(!!onFiles);
    };
    const onLeave = (event: DragEvent) => { if (!event.relatedTarget) setOver(false); };
    const onDrop = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setOver(false);
      onFiles?.([...event.dataTransfer!.files]);
    };
    window.addEventListener("dragover", onOver);
    window.addEventListener("dragleave", onLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragover", onOver);
      window.removeEventListener("dragleave", onLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [onFiles]);
  return over;
}
