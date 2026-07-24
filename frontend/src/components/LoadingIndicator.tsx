'use client';

import React from 'react';
import { motion } from 'framer-motion';
import { Sparkles } from 'lucide-react';

export default function LoadingIndicator() {
  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.3 }}
      className="flex gap-4 p-5 max-w-3xl w-full mx-auto"
    >
      {/* Bot Avatar Skeleton */}
      <div className="w-8 h-8 rounded-full bg-neutral-200 dark:bg-neutral-800 shrink-0 animate-pulse" />

      {/* Text Lines Skeleton */}
      <div className="flex-1 space-y-5 pt-1.5">
        <div className="h-3 bg-neutral-200 dark:bg-neutral-800 rounded-full w-1/4 animate-pulse" />
        <div className="space-y-3">
          <div className="h-3 bg-neutral-200 dark:bg-neutral-800 rounded-full w-full animate-pulse" />
          <div className="h-3 bg-neutral-200 dark:bg-neutral-800 rounded-full w-[90%] animate-pulse" />
          <div className="h-3 bg-neutral-200 dark:bg-neutral-800 rounded-full w-full animate-pulse" />
          <div className="h-3 bg-neutral-200 dark:bg-neutral-800 rounded-full w-[80%] animate-pulse" />
        </div>
      </div>
    </motion.div>
  );
}
