import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { createPortal } from "react-dom";
import { createPluginRegistration } from "@embedpdf/core";
import { EmbedPDF, type PDFContextState } from "@embedpdf/core/react";
import {
  PdfAnnotationObject,
  type PdfEngine,
} from "@embedpdf/models";
import { usePdfiumEngine } from "@embedpdf/engines/react";

type AnnotationEvent = {
  type: string;
  committed?: boolean;
  annotation?: PdfAnnotationObject;
};
import {
  DocumentContent,
  DocumentManagerPluginPackage,
} from "@embedpdf/plugin-document-manager/react";
import {
  Viewport,
  ViewportPluginPackage,
} from "@embedpdf/plugin-viewport/react";
import {
  Scroller,
  ScrollPluginPackage,
  ScrollStrategy,
  useScroll,
  useScrollCapability,
} from "@embedpdf/plugin-scroll/react";
import {
  RenderLayer,
  RenderPluginPackage,
} from "@embedpdf/plugin-render/react";
import {
  ZoomPluginPackage,
  ZoomMode,
  useZoom,
} from "@embedpdf/plugin-zoom/react";
import {
  InteractionManagerPluginPackage,
  PagePointerProvider,
} from "@embedpdf/plugin-interaction-manager/react";
import {
  SelectionLayer,
  SelectionPluginPackage,
  type SelectionSelectionMenuProps,
} from "@embedpdf/plugin-selection/react";
import {
  AnnotationLayer,
  AnnotationPluginPackage,
  useAnnotation,
  type AnnotationSelectionMenuProps,
} from "@embedpdf/plugin-annotation/react";
import { HistoryPluginPackage } from "@embedpdf/plugin-history";
import { ThumbnailPluginPackage } from "@embedpdf/plugin-thumbnail/react";
import { useSelectionCapability } from "@embedpdf/plugin-selection/react";
import {
  Box,
  IconButton,
  Tooltip,
  Typography,
} from "@mui/material";
import { useTheme } from "@mui/material/styles";
import { useHistoryCapability } from "@embedpdf/plugin-history/react";
import { PdfSidebar, type SidebarTab } from "./PdfSidebar";
import { usePersistAnnotations } from "../hooks/usePersistAnnotations";
import { AnnotationChromeItems } from "./annotation/AnnotationChromeItems";
import CollapsibleWorkspaceChrome from "./workbench/CollapsibleWorkspaceChrome";
import { WORKSPACE_CHROME_SEPARATOR } from "../lib/workspace-chrome";
import { AnnotationSelectionMenu } from "./annotation/AnnotationSelectionMenu";
import { PdfSearchHighlightLayer } from "./PdfSearchHighlightLayer";
import { PdfSearchControls } from "./PdfSearchControls";
import { STANDARD_COLORS } from "./annotation/constants";
import { usePdfSearch } from "../hooks/usePdfSearch";
import ContentCopyIcon from "@mui/icons-material/ContentCopy";
import VolumeUpIcon from "@mui/icons-material/VolumeUp";
import {
  findSentenceForSelection,
  mapSearchResultsByPage,
  type SentenceWithPageBBoxes,
} from "../lib/pdf-utils";
import { clampPanelRatio, PANEL_RATIOS } from "../lib/panel-ratio";
import {
  firstHighlightableBBox,
  highlightIdSet,
  sentenceById,
  uniqueHighlightBoxes,
} from "../lib/sentence-catalog";


type BBox = {
  page: number;
  x: number;
  y: number;
  width: number;
  height: number;
  page_height: number;
  page_width: number;
};

type Word = {
  text: string;
  x0: number;
  x1: number;
  top: number;
  bottom: number;
  page_width: number;
  page_height: number;
  char_start: number;
  char_end: number;
};

type Sentence = {
  id: number;
  text: string;
  readable?: boolean;
  label: string;
  page: number;
  bbox: [number, number, number, number];
  page_width: number;
  page_height: number;
  bboxes: BBox[];
  words?: Word[];
};

type PageSentence = Sentence & SentenceWithPageBBoxes<BBox>;
type SentencesByPage = { [key: number]: PageSentence[] };

type Props = {
  downloadUrl: string;
  sentences: Sentence[] | null;
  currentId: number | null;
  highlightSentenceIds?: number[] | null;
  scrollToPageNumber?: number | null;
  onJump: (id: number) => void;
  onClearHighlight?: () => void;
  autoScroll: boolean;
  isResizing?: boolean;
  highlightEnabled?: boolean;
  darkMode?: boolean;
  threadId?: string | null;
  fileHash?: string | null;
  mode?: "thread-editable" | "source-readonly";
  chromeHost?: HTMLDivElement | null;
  workspaceChromeSlots?: {
    playback?: React.ReactNode;
    extras?: React.ReactNode;
  };
  workspaceChromeStorageKey?: string;
};

// Memoize tool configuration outside buildPlugins to prevent recreation
const ANNOTATION_TOOLS = [
  {
    id: 'highlight',
    defaults: {
      strokeColor: '#ffeb3b',
      opacity: 0.3,
    },
  },
  {
    id: 'underline',
    defaults: {
      strokeColor: '#2196f3',
      opacity: 1,
    },
  },
  {
    id: 'strikeout',
    defaults: {
      strokeColor: '#f44336',
      opacity: 1,
    },
  },
  {
    id: 'squiggly',
    defaults: {
      strokeColor: '#ff9800',
      opacity: 1,
    },
  },
  {
    id: 'ink',
    defaults: {
      strokeColor: '#f44336',
      strokeWidth: 2,
      opacity: 1,
    },
  },
  {
    id: 'line',
    clickBehavior: {
      enabled: false,
      defaultLength: 100,
      defaultAngle: 0,
    },
    defaults: {
      strokeColor: '#f44336',
      strokeWidth: 2,
      opacity: 1,
    },
  },
  {
    id: 'square',
    clickBehavior: {
      enabled: false,
      defaultSize: { width: 100, height: 100 },
    },
    defaults: {
      strokeColor: '#f44336',
      strokeWidth: 2,
      opacity: 1,
    },
  },
  {
    id: 'circle',
    clickBehavior: {
      enabled: false,
      defaultSize: { width: 100, height: 100 },
    },
    defaults: {
      strokeColor: '#f44336',
      strokeWidth: 2,
      opacity: 1,
    },
  },
];

function buildPlugins(downloadUrl: string) {
  return [
    createPluginRegistration(DocumentManagerPluginPackage, {
      initialDocuments: [{ url: downloadUrl, autoActivate: true }],
    }),
    createPluginRegistration(ViewportPluginPackage, {
      viewportGap: 0,
    }),
    createPluginRegistration(ScrollPluginPackage, {
      defaultStrategy: ScrollStrategy.Vertical,
      defaultPageGap: 1,
    }),
    createPluginRegistration(RenderPluginPackage),
    createPluginRegistration(ZoomPluginPackage, {
      defaultZoomLevel: ZoomMode.FitWidth,
    }),
    createPluginRegistration(InteractionManagerPluginPackage),
    createPluginRegistration(SelectionPluginPackage),
    createPluginRegistration(HistoryPluginPackage),
    createPluginRegistration(AnnotationPluginPackage, {
      annotationAuthor: "AskPDF",
      colorPresets: [...STANDARD_COLORS],
      tools: ANNOTATION_TOOLS,
    }),
    createPluginRegistration(ThumbnailPluginPackage),
  ];
}

function sentencesByPageMap(sentences: Sentence[] | null): SentencesByPage {
  const map: SentencesByPage = {};
  if (!sentences) return map;
  sentences.forEach((s) => {
    if (!s.bboxes) return;
    s.bboxes.forEach((b) => {
      if (!map[b.page]) map[b.page] = [];
      let entry = map[b.page].find((e) => e.id === s.id);
      if (!entry) {
        entry = { ...s, pageBBoxes: [] };
        map[b.page].push(entry);
      }
      entry.pageBBoxes.push(b);
    });
  });
  return map;
}

function SelectionActionMenu({
  selected,
  menuWrapperProps,
  rect,
  documentId,
  onReadAloud,
}: SelectionSelectionMenuProps & { documentId: string; onReadAloud: () => void }) {
  const { provides: selectionCapability } = useSelectionCapability();

  if (!selected) return null;

  return (
    <div {...menuWrapperProps} style={{ ...menuWrapperProps?.style, zIndex: 100 }}>
      <Box
        sx={{
          position: "absolute",
          top: rect.size.height + 8,
          left: 0,
          pointerEvents: "auto",
          minWidth: "max-content",
          display: "flex",
          gap: 0.5,
        }}
      >
        <Tooltip title="Read aloud">
          <IconButton
            size="small"
            onClick={onReadAloud}
            sx={{
              bgcolor: "background.paper",
              boxShadow: 1,
              "&:hover": { bgcolor: "background.default" },
            }}
          >
            <VolumeUpIcon fontSize="small" />
          </IconButton>
        </Tooltip>
        <Tooltip title="Copy selected text">
          <IconButton
            size="small"
            onClick={() => selectionCapability?.copyToClipboard(documentId)}
            sx={{
              bgcolor: "background.paper",
              boxShadow: 1,
              "&:hover": { bgcolor: "background.default" },
            }}
          >
            <ContentCopyIcon fontSize="small" />
          </IconButton>
        </Tooltip>
      </Box>
    </div>
  );
}

function PdfWorkspaceChromePortal({
  chromeHost,
  storageKey,
  pdfSearch,
  mode,
  documentId,
  showSidebar,
  onToggleSidebar,
  isHistoryProcessingRef,
  workspaceChromeSlots,
}: {
  chromeHost: HTMLDivElement;
  storageKey: string;
  pdfSearch: ReturnType<typeof usePdfSearch>;
  mode: "thread-editable" | "source-readonly";
  documentId: string;
  showSidebar: boolean;
  onToggleSidebar: () => void;
  isHistoryProcessingRef: React.MutableRefObject<boolean>;
  workspaceChromeSlots?: {
    playback?: React.ReactNode;
    extras?: React.ReactNode;
  };
}) {
  const items = useMemo(() => {
    const entries: Array<React.ReactNode | typeof WORKSPACE_CHROME_SEPARATOR> = [];

    if (mode === "thread-editable") {
      entries.push(
        <AnnotationChromeItems
          documentId={documentId}
          showSidebar={showSidebar}
          onToggleSidebar={onToggleSidebar}
          isHistoryProcessingRef={isHistoryProcessingRef}
        />,
      );
    }

    entries.push(
      <PdfSearchControls search={pdfSearch} />,
      WORKSPACE_CHROME_SEPARATOR,
      workspaceChromeSlots?.playback,
      workspaceChromeSlots?.extras,
    );
    return entries;
  }, [
    documentId,
    isHistoryProcessingRef,
    mode,
    onToggleSidebar,
    pdfSearch,
    showSidebar,
    workspaceChromeSlots?.extras,
    workspaceChromeSlots?.playback,
  ]);

  return createPortal(
    <CollapsibleWorkspaceChrome
      items={items}
      storageKey={storageKey}
      ariaLabel="Document tools"
    />,
    chromeHost,
  );
}

function DocumentLoadedSync({
  isLoaded,
  setPdfLoaded,
}: {
  isLoaded: boolean;
  setPdfLoaded: (v: boolean) => void;
}) {
  useEffect(() => {
    if (!isLoaded) {
      setPdfLoaded(false);
      return;
    }
    const t = window.setTimeout(() => setPdfLoaded(true), 150);
    return () => window.clearTimeout(t);
  }, [isLoaded, setPdfLoaded]);
  return null;
}

function EmbedPdfDocumentBody({
  documentId,
  pdfEngine,
  downloadUrl: _downloadUrl,
  sentences,
  currentId,
  highlightSentenceIds = null,
  scrollToPageNumber = null,
  onJump,
  onClearHighlight,
  autoScroll,
  isResizing,
  highlightEnabled,
  darkMode,
  threadId,
  fileHash,
  mode = "thread-editable",
  chromeHost = null,
  workspaceChromeSlots,
  workspaceChromeStorageKey = "documents-workspace-chrome",
  pdfLoaded,
  setPdfLoaded,
  isHistoryProcessingRef,
}: Props & {
  documentId: string;
  pdfEngine: PdfEngine<Blob>;
  pdfLoaded: boolean;
  setPdfLoaded: (v: boolean) => void;
  isHistoryProcessingRef: React.MutableRefObject<boolean>;
}) {
  const theme = useTheme();
  const [showSidebar, setShowSidebar] = useState(false);
  const [sidebarTab, setSidebarTab] = useState<SidebarTab>("thumbnails");
  const [sidebarWidthRatio, setSidebarWidthRatio] = useState(PANEL_RATIOS.pdfSidebar.default);
  const [commentComposerRequest, setCommentComposerRequest] = useState(0);
  const containerRef = useRef<HTMLDivElement>(null);

  const { provides: zoomScope } = useZoom(documentId);
  const zoomRef = useRef(zoomScope);
  zoomRef.current = zoomScope;

  const byPage = useMemo(() => sentencesByPageMap(sentences), [sentences]);
  const pdfSearch = usePdfSearch({
    documentId,
    engine: pdfEngine,
    resetKey: fileHash,
  });
  const searchByPage = useMemo(
    () => mapSearchResultsByPage(pdfSearch.results),
    [pdfSearch.results],
  );

  const { provides: annotationApi } = useAnnotation(documentId);
  const { provides: selectionCapability } = useSelectionCapability();
  const { provides: scrollApi } = useScroll(documentId);
  const scrollRef = useRef(scrollApi);
  const { provides: scrollCapability } = useScrollCapability();
  const [layoutReadyTick, setLayoutReadyTick] = useState(0);
  useEffect(() => {
    if (!scrollCapability) return undefined;
    return scrollCapability.onLayoutReady((event) => {
      if (event.documentId === documentId) {
        setLayoutReadyTick((tick) => tick + 1);
      }
    });
  }, [documentId, scrollCapability]);
  scrollRef.current = scrollApi;
  const { provides: historyApi } = useHistoryCapability();
  const historyRef = useRef({ provides: historyApi });
  historyRef.current = { provides: historyApi };
  const {
    hydrateAnnotationsRef,
    schedulePersistAnnotations,
  } = usePersistAnnotations({
    annotationApi,
    historyApi,
    threadId: mode === "thread-editable" ? threadId : null,
    fileHash: mode === "thread-editable" ? fileHash : null,
    pdfLoaded,
  });

  useEffect(() => {
    const activeResult = pdfSearch.activeResult;
    const firstRect = activeResult?.rects[0];
    if (!activeResult || !firstRect) return;

    scrollRef.current?.scrollToPage({
      pageNumber: activeResult.pageIndex + 1,
      pageCoordinates: {
        x: firstRect.origin.x,
        y: firstRect.origin.y,
      },
      alignY: 35,
      behavior: "smooth",
    });
  }, [pdfSearch.activeResult, pdfSearch.navigationVersion]);


  useEffect(() => {
    const savedRatio = window.localStorage.getItem("askpdf.pdfSidebarWidthRatio");
    const parsedRatio = savedRatio ? Number(savedRatio) : NaN;
    if (Number.isFinite(parsedRatio) && parsedRatio > 0) {
      setSidebarWidthRatio(clampPanelRatio(parsedRatio, PANEL_RATIOS.pdfSidebar));
    }

    const savedTab = window.localStorage.getItem("askpdf.pdfSidebarTab");
    if (savedTab === "comments" || savedTab === "thumbnails") {
      setSidebarTab(savedTab);
    }
  }, []);

  useEffect(() => {
    window.localStorage.setItem("askpdf.pdfSidebarWidthRatio", String(sidebarWidthRatio));
  }, [sidebarWidthRatio]);

  useEffect(() => {
    window.localStorage.setItem("askpdf.pdfSidebarTab", sidebarTab);
  }, [sidebarTab]);

  const openCommentsPane = useCallback(() => {
    setShowSidebar(true);
    setSidebarTab("comments");
    setCommentComposerRequest((value) => value + 1);
  }, []);

  useEffect(() => {
    // Priority: Don't let TTS scroll fight with a manual history undo/redo
    if (isHistoryProcessingRef.current) return;

    if (!autoScroll || currentId === null || !sentences) return;
    const highlightIds = highlightIdSet(currentId, highlightSentenceIds);
    const bbox = firstHighlightableBBox(sentences, [...highlightIds]);
    if (!bbox || !scrollRef.current) return;
    scrollRef.current.scrollToPage({
      pageNumber: bbox.page,
      pageCoordinates: {
        x: bbox.x,
        y: bbox.y,
      },
      alignY: 35,
      behavior: layoutReadyTick > 1 ? "auto" : "smooth",
    });
  }, [
    layoutReadyTick,
    currentId,
    highlightSentenceIds,
    autoScroll,
    sentences,
    isHistoryProcessingRef,
  ]);

  useEffect(() => {
    if (isHistoryProcessingRef.current) return;
    if (!scrollToPageNumber || scrollToPageNumber < 1 || !scrollRef.current) return;
    scrollRef.current.scrollToPage({
      pageNumber: scrollToPageNumber,
      alignY: 20,
      behavior: layoutReadyTick > 1 ? "auto" : "smooth",
    });
  }, [isHistoryProcessingRef, layoutReadyTick, scrollToPageNumber]);

  const scrollToAnnotation = useCallback(
    (anno: PdfAnnotationObject) => {
      if (!scrollApi) return;
      scrollApi.scrollToPage({
        pageNumber: anno.pageIndex + 1,
        pageCoordinates: {
          x: anno.rect.origin.x,
          y: anno.rect.origin.y,
        },
        alignY: 50,
        behavior: "smooth",
      });
    },
    [scrollApi]
  );

  const isCommittedMutationEvent = useCallback((event: AnnotationEvent) => {
    return (
      ["create", "update", "delete"].includes(event.type) &&
      Boolean(event.committed)
    );
  }, []);

  // Persistence / DB Sync & Auto-scroll on all committed changes (Undo/Redo/etc)
  useEffect(() => {
    if (!annotationApi || mode !== "thread-editable") return;
    const sub = annotationApi.onAnnotationEvent((event) => {
      if (event.type === "loaded") return;

      // 1. Schedule debounced persistence save
      if (isCommittedMutationEvent(event)) {
        if (!hydrateAnnotationsRef.current) {
          schedulePersistAnnotations();
        }
      }

      // 2. Auto-scroll on Undo/Redo
      // Only scroll during history actions to avoid locking the scroll during normal interaction.
      if (isCommittedMutationEvent(event) && isHistoryProcessingRef.current) {
        if (event.annotation) {
          scrollToAnnotation(event.annotation);
        }
      }
    });
    return () => sub();
  }, [
    annotationApi,
    documentId,
    isCommittedMutationEvent,
    mode,
    schedulePersistAnnotations,
    scrollToAnnotation,
  ]);

  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "c") {
        const target = e.target as HTMLElement;
        if (target && ["INPUT", "TEXTAREA"].includes(target.tagName)) {
          return;
        }

        const selectionState = selectionCapability?.getState(documentId);
        if (selectionState?.selection) {
          e.preventDefault();
          selectionCapability?.copyToClipboard(documentId);
        }
        return;
      }

      // Handle Delete/Backspace
      if (mode === "thread-editable" && (e.key === "Delete" || e.key === "Backspace")) {
        const target = e.target as HTMLElement;
        if (target && ["INPUT", "TEXTAREA"].includes(target.tagName)) {
          return;
        }
        const selection = annotationApi?.getSelectedAnnotations() || [];
        if (selection.length > 0) {
          e.preventDefault();
          annotationApi?.deleteAnnotations(
            selection.map((s) => ({
              pageIndex: s.object.pageIndex,
              id: s.object.id,
            }))
          );
        }
        return;
      }

      // Handle Undo/Redo shortcuts (Cmd+Z / Cmd+Shift+Z)
      if (mode === "thread-editable" && (e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") {
        const { provides: history } = historyRef.current;
        if (!history) return;

        e.preventDefault();
        isHistoryProcessingRef.current = true;
        
        if (e.shiftKey) {
          if (history.canRedo()) history.redo();
        } else {
          if (history.canUndo()) history.undo();
        }

        setTimeout(() => {
          isHistoryProcessingRef.current = false;
        }, 150);
      }
    };

    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [annotationApi, documentId, mode, selectionCapability]);

  const handlePageContextMenuCapture = useCallback(
    (e: React.MouseEvent) => {
      const selectionState = selectionCapability?.getState(documentId);
      if (!selectionState?.selection) return;

      e.preventDefault();
      selectionCapability?.copyToClipboard(documentId);
    },
    [documentId, selectionCapability]
  );

  /** Panel split drag ended — refit once. Do not depend on `zoomScope` identity (it changes every render and would refit every frame → scroll flicker). */
  useEffect(() => {
    if (isResizing) return;
    zoomRef.current?.requestZoom(ZoomMode.FitWidth);
  }, [isResizing]);

  /** Refit when the viewer container width changes (window/panel resize), not on every scroll. */
  useEffect(() => {
    const el = containerRef.current;
    if (typeof ResizeObserver === "undefined" || !el) return;

    let lastWidth = Math.round(el.getBoundingClientRect().width);
    let rafId: number | null = null;

    const scheduleFit = () => {
      if (rafId !== null) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        rafId = null;
        zoomRef.current?.requestZoom(ZoomMode.FitWidth);
      });
    };

    const ro = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (!entry) return;
      const w = Math.round(entry.contentRect.width);
      if (Math.abs(w - lastWidth) < 2) return;
      lastWidth = w;
      scheduleFit();
    });

    ro.observe(el);
    return () => {
      ro.disconnect();
      if (rafId !== null) cancelAnimationFrame(rafId);
    };
  }, [documentId]);

  const handleReadSelectedTextAloud = useCallback(
    () => {
      const selections = selectionCapability?.getFormattedSelection(documentId) || [];
      const sentence = findSentenceForSelection(selections, byPage);

      if (sentence) {
        onJump(sentence.id);
      }

      selectionCapability?.clear(documentId);
    },
    [byPage, documentId, onJump, selectionCapability],
  );

  const handlePageClick = useCallback(
    (e: React.MouseEvent) => {
      const target = e.target as HTMLElement;
      
      // Don't deselect if clicking on obvious UI elements
      if (
        target.tagName === 'BUTTON' ||
        target.tagName === 'INPUT' ||
        target.tagName === 'TEXTAREA' ||
        target.tagName === 'A' ||
        target.closest('button, input, textarea, a, [role="button"]')
      ) {
        return;
      }

      // If clicking on canvas, svg, or img (the actual PDF content), deselect annotation
      // This is the most reliable way to detect clicks on the page background
      if (
        target.tagName === 'CANVAS' ||
        target.tagName === 'SVG' ||
        target.tagName === 'IMG' ||
        target.closest('canvas, svg, img')
      ) {
        onClearHighlight?.();
        annotationApi?.deselectAnnotation();
      }
    },
    [annotationApi, onClearHighlight]
  );

  const renderPage = useCallback(
    (props: {
      pageIndex: number;
      width: number;
      height: number;
    }) => {
      const { pageIndex, width, height } = props;
      const zoomState = zoomRef.current?.getState();
      const scale = zoomState?.currentZoomLevel || 1;
      const pageNumber = pageIndex + 1;
      const pageSearchResults = searchByPage[pageNumber] || [];
      const searchHighlightLayer = (
        <PdfSearchHighlightLayer
          results={pageSearchResults}
          activeIndex={pdfSearch.activeIndex}
          scale={scale}
        />
      );

      if (!highlightEnabled) {
        return (
          <div
            style={{
              position: "relative",
              width,
              height,
              marginBottom: 0,
            }}
            onContextMenuCapture={handlePageContextMenuCapture}
            onClick={handlePageClick}
          >
            <PagePointerProvider
              documentId={documentId}
              pageIndex={pageIndex}
              scale={scale}
            >
              <RenderLayer
                documentId={documentId}
                pageIndex={pageIndex}
                scale={scale}
              />
              <SelectionLayer
                documentId={documentId}
                pageIndex={pageIndex}
                scale={scale}
                selectionMenu={(props) => (
                  <SelectionActionMenu
                    {...props}
                    documentId={documentId}
                    onReadAloud={handleReadSelectedTextAloud}
                  />
                )}
              />
              {mode === "thread-editable" && <AnnotationLayer
                documentId={documentId}
                pageIndex={pageIndex}
                scale={scale}
                selectionMenu={(props) => (
                  <AnnotationSelectionMenu
                    {...props}
                    documentId={documentId}
                    onOpenComments={openCommentsPane}
                  />
                )}
              />}
              {searchHighlightLayer}
            </PagePointerProvider>
          </div>
        );
      }

      const pageData = byPage[pageNumber] || [];
      const activeIds = highlightIdSet(currentId, highlightSentenceIds);
      const activeSentences = pageData.filter((sentence) => activeIds.has(sentence.id));

      return (
        <div
          style={{
            position: "relative",
            width,
            height,
            marginBottom: 0,
          }}
          onContextMenuCapture={handlePageContextMenuCapture}
          onClick={handlePageClick}
        >
          <PagePointerProvider
            documentId={documentId}
            pageIndex={pageIndex}
            scale={scale}
          >
            <RenderLayer
              documentId={documentId}
              pageIndex={pageIndex}
              scale={scale}
            />
            <SelectionLayer
              documentId={documentId}
              pageIndex={pageIndex}
              scale={scale}
              selectionMenu={(props) => (
                <SelectionActionMenu
                  {...props}
                  documentId={documentId}
                  onReadAloud={handleReadSelectedTextAloud}
                />
              )}
            />
            {mode === "thread-editable" && <AnnotationLayer
              documentId={documentId}
              pageIndex={pageIndex}
              scale={scale}
              selectionMenu={(props) => (
                <AnnotationSelectionMenu
                  {...props}
                  documentId={documentId}
                  onOpenComments={openCommentsPane}
                />
              )}
            />}
            {searchHighlightLayer}
            {activeSentences.length ? (
              <div
                style={{
                  position: "absolute",
                  inset: 0,
                  pointerEvents: "none",
                  zIndex: 25,
                }}
              >
                {uniqueHighlightBoxes(
                  activeSentences.flatMap((activeSentence) => activeSentence.pageBBoxes),
                ).map((bbox, idx) => (
                  <div
                    key={`highlight-box-${bbox.page}-${bbox.x}-${bbox.y}-${idx}`}
                    data-pdf-highlight-box="true"
                    style={{
                      position: "absolute",
                      left: `${(bbox.x / bbox.page_width) * 100}%`,
                      top: `${(bbox.y / bbox.page_height) * 100}%`,
                      width: `${(bbox.width / bbox.page_width) * 100}%`,
                      height: `${(bbox.height / bbox.page_height) * 100}%`,
                      backgroundColor: "rgba(0, 180, 255, 0.28)",
                    }}
                  />
                ))}
              </div>
            ) : null}
          </PagePointerProvider>
        </div>
      );
    },
    [
      documentId,
      byPage,
      currentId,
      highlightSentenceIds,
      highlightEnabled,
      searchByPage,
      pdfSearch.activeIndex,
      handlePageContextMenuCapture,
      handlePageClick,
      handleReadSelectedTextAloud,
      openCommentsPane,
    ],
  );

  // Use function ref pattern for stable callback identity
  const renderPageRef = useRef(renderPage);
  renderPageRef.current = renderPage;

  const viewportBg = darkMode ? theme.palette.background.default : "#f1f3f5";

  return (
    <DocumentContent documentId={documentId}>
      {({ isLoaded }) => {
        if (!isLoaded) {
          return (
            <Box sx={{ p: 2 }}>
              <Typography>Loading PDF...</Typography>
            </Box>
          );
        }
        return (
          <>
            <DocumentLoadedSync
              isLoaded={isLoaded}
              setPdfLoaded={setPdfLoaded}
            />

            {chromeHost ? (
              <PdfWorkspaceChromePortal
                chromeHost={chromeHost}
                storageKey={workspaceChromeStorageKey}
                pdfSearch={pdfSearch}
                mode={mode}
                documentId={documentId}
                showSidebar={showSidebar}
                onToggleSidebar={() => setShowSidebar((value) => !value)}
                isHistoryProcessingRef={isHistoryProcessingRef}
                workspaceChromeSlots={workspaceChromeSlots}
              />
            ) : null}

            <Box
              sx={{
                display: "flex",
                flex: 1,
                minHeight: 0,
                width: "100%",
                overflow: "hidden",
              }}
            >
              {mode === "thread-editable" && showSidebar && (
                <PdfSidebar
                  documentId={documentId}
                  widthRatio={sidebarWidthRatio}
                  activeTab={sidebarTab}
                  onTabChange={setSidebarTab}
                  onWidthRatioChange={setSidebarWidthRatio}
                  onToggleSidebar={() => setShowSidebar(false)}
                  commentComposerRequest={commentComposerRequest}
                />
              )}
              <Box
                ref={containerRef}
                onDragStart={(e) => e.preventDefault()}
                sx={{
                  position: "relative",
                  flex: 1,
                  minHeight: 0,
                  minWidth: 0,
                  display: "flex",
                  flexDirection: "column",
                  "& img, & svg, & canvas": {
                    WebkitUserDrag: "none",
                    userDrag: "none",
                  },
                }}
              >
                {darkMode && !pdfLoaded && (
                  <Box
                    sx={{
                      position: "absolute",
                      inset: 0,
                      zIndex: 100,
                      bgcolor: theme.palette.background.default,
                      color: theme.palette.text.primary,
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      flexDirection: "column",
                    }}
                  >
                    <Typography variant="h6" sx={{ mb: 2 }}>
                      Rendering PDF...
                    </Typography>
                    <Typography variant="body2" color="text.secondary">
                      Preparing dark mode view
                    </Typography>
                  </Box>
                )}
                <Box
                  sx={{
                    flex: 1,
                    minHeight: 0,
                    position: "relative",
                    filter:
                      darkMode && pdfLoaded
                        ? "invert(0.92) hue-rotate(180deg) brightness(0.85)"
                        : undefined,
                    /** Own compositor layer to reduce full-layer repaints while scrolling with CSS filter. */
                    transform:
                      darkMode && pdfLoaded ? "translateZ(0)" : undefined,
                    visibility: darkMode && !pdfLoaded ? "hidden" : "visible",
                  }}
                >
                  <Viewport
                    documentId={documentId}
                    style={{
                      height: "100%",
                      width: "100%",
                      backgroundColor: viewportBg,
                    }}
                  >
                    <Scroller documentId={documentId} renderPage={renderPageRef.current} />
                  </Viewport>
                </Box>
              </Box>
            </Box>
          </>
        );
      }}
    </DocumentContent>
  );
}

const PdfViewer = React.memo(function PdfViewer({
  downloadUrl,
  sentences,
  currentId,
  highlightSentenceIds = null,
  scrollToPageNumber = null,
  onJump,
  onClearHighlight,
  autoScroll,
  isResizing,
  highlightEnabled = true,
  darkMode = false,
  threadId = null,
  fileHash = null,
  mode = "thread-editable",
  chromeHost = null,
  workspaceChromeSlots,
  workspaceChromeStorageKey = "documents-workspace-chrome",
}: Props) {
  const theme = useTheme();
  const { engine, isLoading, error } = usePdfiumEngine();
  const plugins = useMemo(() => buildPlugins(downloadUrl), [fileHash]);
  const [pdfLoaded, setPdfLoaded] = useState(false);
  const isHistoryProcessingRef = useRef(false);

  useEffect(() => {
    setPdfLoaded(false);
  }, [fileHash]);

  if (error) {
    return (
      <Box sx={{ p: 2 }}>
        <Typography color="error">Failed to initialize PDF engine.</Typography>
      </Box>
    );
  }

  if (isLoading || !engine) {
    return (
      <Box
        sx={{
          height: "100%",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          bgcolor: darkMode ? theme.palette.background.default : "transparent",
        }}
      >
        <Typography sx={{ p: 2 }}>Loading PDF engine...</Typography>
      </Box>
    );
  }

  return (
    <Box
      sx={{
        height: "100%",
        width: "100%",
        display: "flex",
        flexDirection: "column",
        alignItems: "stretch",
        bgcolor: darkMode ? theme.palette.background.default : "transparent",
        p: 0,
        m: 0,
        boxSizing: "border-box",
        position: "relative",
        overflow: "hidden",
      }}
    >
      <EmbedPDF key={fileHash} engine={engine} plugins={plugins}>
        {(ctx: PDFContextState) =>
          ctx.activeDocumentId ? (
            <EmbedPdfDocumentBody
              documentId={ctx.activeDocumentId}
              pdfEngine={engine}
              downloadUrl={downloadUrl}
              sentences={sentences}
              currentId={currentId}
              highlightSentenceIds={highlightSentenceIds}
              scrollToPageNumber={scrollToPageNumber}
              onJump={onJump}
              onClearHighlight={onClearHighlight}
              autoScroll={autoScroll}
              isResizing={isResizing}
              highlightEnabled={highlightEnabled}
              darkMode={darkMode}
              threadId={threadId}
              fileHash={fileHash}
              mode={mode}
              chromeHost={chromeHost}
              workspaceChromeSlots={workspaceChromeSlots}
              workspaceChromeStorageKey={workspaceChromeStorageKey}
              pdfLoaded={pdfLoaded}
              setPdfLoaded={setPdfLoaded}
              isHistoryProcessingRef={isHistoryProcessingRef}
            />
          ) : null
        }
      </EmbedPDF>
    </Box>
  );
});

export default PdfViewer;
