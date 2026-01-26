//
//  EditorView.swift
//  RotationCorrection
//
//  View for editing and correcting image rotation.
//

import SwiftUI

/// View for editing image rotation
struct EditorView: View {
    @StateObject private var viewModel: EditorViewModel
    @Environment(\.dismiss) private var dismiss
    @State private var showingOriginal = false
    
    init(viewModel: EditorViewModel) {
        _viewModel = StateObject(wrappedValue: viewModel)
    }
    
    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                // Image preview area
                imagePreview
                
                Divider()
                
                // Controls
                controlPanel
            }
            .navigationTitle("Edit Rotation")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        Task {
                            await viewModel.saveToGallery()
                        }
                    }
                    .disabled(viewModel.isSaving || viewModel.correctedImage == nil)
                }
            }
            .overlay {
                if viewModel.isProcessing {
                    LoadingOverlay(message: "Analyzing...")
                }
                if viewModel.isSaving {
                    LoadingOverlay(message: "Saving...")
                }
            }
            .alert("Saved!", isPresented: $viewModel.saveSuccess) {
                Button("OK") { dismiss() }
            } message: {
                Text("The corrected photo has been saved to your library.")
            }
            .alert("Error", isPresented: .constant(viewModel.errorMessage != nil)) {
                Button("OK") { viewModel.errorMessage = nil }
            } message: {
                Text(viewModel.errorMessage ?? "")
            }
        }
        .task {
            await viewModel.analyzeImage()
        }
    }
    
    private var imagePreview: some View {
        GeometryReader { geometry in
            ZStack {
                Color.black
                
                if let image = showingOriginal ? viewModel.originalImage : viewModel.correctedImage {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFit()
                        .frame(maxWidth: geometry.size.width, maxHeight: geometry.size.height)
                }
                
                // Original/Corrected toggle indicator
                VStack {
                    HStack {
                        Spacer()
                        Text(showingOriginal ? "Original" : "Corrected")
                            .font(.caption)
                            .fontWeight(.medium)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(.ultraThinMaterial)
                            .clipShape(Capsule())
                            .padding()
                    }
                    Spacer()
                }
            }
        }
        .gesture(
            LongPressGesture(minimumDuration: 0.1)
                .onChanged { _ in showingOriginal = true }
                .onEnded { _ in showingOriginal = false }
        )
    }
    
    private var controlPanel: some View {
        VStack(spacing: 16) {
            // Rotation info
            if let result = viewModel.rotationResult {
                rotationInfoView(result)
            }
            
            // Quick rotation buttons
            quickRotationButtons
            
            // Manual adjustment slider
            manualAdjustmentSlider
            
            // Action buttons
            actionButtons
        }
        .padding()
        .background(Color(.systemBackground))
    }
    
    private func rotationInfoView(_ result: RotationResult) -> some View {
        VStack(spacing: 4) {
            Text("Detected: \(result.predictedAngle, specifier: "%.1f")°")
                .font(.headline)
            Text(result.rotationDescription)
                .font(.subheadline)
                .foregroundStyle(.secondary)
            Text("Inference: \(result.processingTime * 1000, specifier: "%.0f")ms")
                .font(.caption)
                .foregroundStyle(.tertiary)
        }
    }
    
    private var quickRotationButtons: some View {
        HStack(spacing: 24) {
            Button {
                viewModel.rotate90CounterClockwise()
            } label: {
                Image(systemName: "rotate.left")
                    .font(.title2)
            }
            .buttonStyle(.bordered)
            
            Button {
                viewModel.resetCorrection()
            } label: {
                Image(systemName: "arrow.uturn.backward")
                    .font(.title2)
            }
            .buttonStyle(.bordered)
            
            Button {
                viewModel.applyAutoCorrection()
            } label: {
                Image(systemName: "wand.and.stars")
                    .font(.title2)
            }
            .buttonStyle(.borderedProminent)
            
            Button {
                viewModel.rotate90Clockwise()
            } label: {
                Image(systemName: "rotate.right")
                    .font(.title2)
            }
            .buttonStyle(.bordered)
        }
    }
    
    private var manualAdjustmentSlider: some View {
        VStack(spacing: 8) {
            HStack {
                Text("Manual Adjustment")
                    .font(.subheadline)
                    .foregroundStyle(.secondary)
                Spacer()
                Text("\(viewModel.manualAdjustment, specifier: "%+.1f")°")
                    .font(.subheadline)
                    .monospacedDigit()
            }
            
            Slider(
                value: Binding(
                    get: { viewModel.manualAdjustment },
                    set: { viewModel.updateManualAdjustment($0) }
                ),
                in: -180...180,
                step: 0.5
            )
        }
    }
    
    private var actionButtons: some View {
        HStack {
            Text("Hold image to compare with original")
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer()
            Text("Total: \(viewModel.totalRotation, specifier: "%+.1f")°")
                .font(.caption)
                .fontWeight(.medium)
        }
    }
}
